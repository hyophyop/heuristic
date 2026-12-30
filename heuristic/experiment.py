"""Single-writer experiment directory with an append-only trial ledger."""

import fcntl
import hashlib
import json
import math
import runpy
import secrets
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from . import __version__, runner


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    data = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runtime():
    return dict(runner.environment(), version=__version__,
                runner_hash=digest(Path(runner.__file__)), evaluator_hash=digest(Path(__file__)))


def init(task, root, budget, timeout, memory_mb, seed):
    if budget < 2 or timeout < 1 or memory_mb < 64:
        raise ValueError("Need >=2 trials including baseline, >=1 second and >=64 MiB")
    source = (task / "task.py").read_bytes()
    baseline = (task / "baseline.py").read_text(encoding="utf-8")
    env = runtime()
    root.mkdir(parents=True, exist_ok=False)
    (root / "task.py").write_bytes(source)
    (root / "candidates").mkdir()
    (root / "trials.jsonl").touch()
    save(root / "config.json", dict(budget=budget, timeout=timeout, memory_mb=memory_mb,
                                    seed=seed, task_hash=digest(root / "task.py"), env=env))
    (root / "config.sha256").write_text(digest(root / "config.json"))
    with experiment(root) as exp:
        return exp.trial(baseline, "Reference policy", None)


@contextmanager
def experiment(root):
    with (root / "trials.jsonl").open("r+", encoding="utf-8") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        yield Experiment(root, ledger)


def check_disjoint(dev, holdout, identity):
    """Use original sample identity, even when transformations or groups differ."""
    seen = {identity(case) for case in dev}
    if any(identity(case) in seen for case in holdout):
        raise ValueError("Development and holdout identities overlap")


def grouped_comparison(cases, baseline, candidate):
    """Within-group paired differences with a bounded, distribution-free 95% interval."""
    groups = defaultdict(list)
    for case, a, b in zip(cases, baseline, candidate, strict=True):
        groups[case[0]].append(b - a)
    results = {}
    for name, ds in groups.items():
        n = len(ds)
        delta = statistics.mean(ds)
        # Hoeffding for independent pairs, each difference in [-1, 1].
        radius = math.sqrt(2 * math.log(40) / n)
        results[name] = dict(n=n, wins=sum(x < 0 for x in ds), losses=sum(x > 0 for x in ds),
                             loss_delta=delta, delta_interval=[max(-1, delta-radius), min(1, delta+radius)])
    return results


def run_checked(source, inputs, timeout, memory, chunk, verify):
    def predict(data, batch):
        predictions, ms = [], 0
        for i in range(0, len(data), batch):
            output, elapsed = runner.run(source, data[i:i+batch], timeout, memory)
            predictions.extend(output)
            ms += elapsed
        return predictions, ms

    predictions, ms = predict(inputs, chunk)
    if verify:
        reverse, _ = predict(inputs[::-1], max(1, chunk//2))
        if json.dumps(predictions, sort_keys=True) != json.dumps(reverse[::-1], sort_keys=True):
            raise runner.RunError("Prediction changed with input order or batch size")
    return predictions, ms


def score(task, cases, predictions):
    try:
        if "batch_loss" in task:
            values, details = task["batch_loss"](cases, predictions)
        else:
            values = [task["loss"](x, target, prediction)
                      for (_, x, target), prediction in zip(cases, predictions, strict=True)]
            details = None
    except ValueError as exc:
        raise runner.RunError(f"invalid prediction: {exc}") from exc
    groups = defaultdict(list)
    losses = []
    for (group, _, _), loss in zip(cases, values, strict=True):
        if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
            raise ValueError("Task loss must be finite and nonnegative")
        groups[group].append(loss)
        losses.append(loss)
    averages = {k: statistics.mean(v) for k, v in groups.items()}
    worst = sorted(range(len(losses)), key=losses.__getitem__, reverse=True)[:3]
    return dict(n=len(losses), mean=statistics.mean(losses), groups=averages,
                worst_group=max(averages.values()), worst_cases=[
                    dict(index=i, group=cases[i][0], loss=losses[i]) for i in worst
                ], losses=losses, **({"episodes": details} if details is not None else {}))


def frontier(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    keys = ("mean", "worst_group", "bytes", "batch_ms")

    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    return [r["id"] for r in valid if not any(dominates(s, r) for s in valid)]


class Experiment:
    def __init__(self, root, ledger):
        self.root = root
        self.ledger = ledger
        self.rows = [json.loads(line) for line in ledger]
        self.config_hash = digest(root / "config.json")
        if self.config_hash != (root / "config.sha256").read_text():
            raise ValueError("Configuration changed")
        self.cfg = read(root / "config.json")
        if digest(root / "task.py") != self.cfg["task_hash"] or runtime() != self.cfg["env"]:
            raise ValueError("Task or runtime changed. Start a new experiment.")
        # Only reviewed evaluator code may run on the host.
        self.task = runpy.run_path(str(root / "task.py"))
        for name in ("MAX_MEAN", "MAX_GROUP"):
            limit = self.task[name]
            if not (math.isfinite(limit) and limit >= 0):
                raise ValueError("Invalid acceptance threshold")

    def cases(self, split, seed):
        data = list(self.task["cases"](split, seed))
        if not data:
            raise ValueError("Empty evaluation set")
        encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
        return data, hashlib.sha256(encoded).hexdigest()

    def source(self, index):
        if not 0 <= index < len(self.rows):
            raise ValueError("Unknown candidate")
        row = self.rows[index]
        path = self.root / "candidates" / f"{index}.py"
        if digest(path) != row["sha256"]:
            raise ValueError("Candidate changed")
        return path.read_text(encoding="utf-8")

    def evaluate(self, source, cases, verify=False):
        inputs = [x for _, x, _ in cases]
        outputs, elapsed = run_checked(source, inputs, self.cfg["timeout"], self.cfg["memory_mb"],
                                       self.task.get("BATCH", len(inputs)),
                                       verify and self.task.get("VERIFY_ORDER", False))
        start = time.monotonic()
        metrics = score(self.task, cases, outputs)
        return dict(metrics, batch_ms=elapsed, scoring_ms=round(1000*(time.monotonic()-start), 3))

    def trial(self, source, hypothesis, parent):
        if (self.root / "frozen.json").exists():
            raise ValueError("Experiment frozen")
        index = len(self.rows)
        if index >= self.cfg["budget"]:
            raise ValueError("Trial budget exhausted")
        if parent is not None:
            self.source(parent)
        cases, key = self.cases("dev", self.cfg["seed"])
        if index and key != self.rows[0]["cases_hash"]:
            raise ValueError("Development cases changed")
        path = self.root / "candidates" / f"{index}.py"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(source)
        row = dict(id=index, parent=parent, hypothesis=hypothesis, sha256=digest(path),
                   bytes=path.stat().st_size, cases_hash=key, split="dev")
        try:
            row.update(self.evaluate(source, cases), status="ok")
        except runner.RunError as exc:
            row.update(status="error", error=str(exc))
        self.ledger.write(json.dumps(row, allow_nan=False) + "\n")
        self.ledger.flush()
        self.rows.append(row)
        return row

    def freeze(self, index):
        for i in (0, index):
            self.source(i)
            if self.rows[i]["status"] != "ok":
                raise ValueError("Baseline and candidate must have successful trials")
        record = dict(id=index, sha256=self.rows[index]["sha256"], config=self.config_hash,
                      ledger=digest(self.root / "trials.jsonl"))
        save(self.root / "frozen.json", record)
        return record

    def frozen(self):
        record = read(self.root / "frozen.json")
        index = record["id"]
        if (record["config"] != self.config_hash
                or record["ledger"] != digest(self.root / "trials.jsonl")
                or record["sha256"] != self.rows[index]["sha256"]):
            raise ValueError("Frozen experiment modified")
        self.source(0)
        self.source(index)
        return record

    def validate(self):
        frozen = self.frozen()
        index = frozen["id"]
        seed = secrets.randbits(64)
        while seed == self.cfg["seed"]:
            seed = secrets.randbits(64)
        # Reserve the only attempt before generating any unseen data.
        save(self.root / "attempt.json", dict(seed=seed, frozen=frozen))
        cases, key = self.cases("holdout", seed)
        if key == self.rows[0]["cases_hash"]:
            raise ValueError("Holdout matches development set")
        if "identity" in self.task:
            dev, _ = self.cases("dev", self.cfg["seed"])
            check_disjoint(dev, cases, self.task["identity"])
        result = dict(frozen=frozen, seed=seed, cases_hash=key, split="holdout", passed=False)
        try:
            base = self.evaluate(self.source(0), cases, verify=True)
            final = self.evaluate(self.source(index), cases, verify=True) if index else base
            diff = [a - b for a, b in zip(final["losses"], base["losses"], strict=True)]
            if self.task.get("BINARY_LOSS"):
                result["paired_groups"] = grouped_comparison(cases, base["losses"], final["losses"])
            result.update(baseline=base, candidate=final, paired_delta=statistics.mean(diff),
                          wins=sum(d < 0 for d in diff), ties=diff.count(0),
                          passed=(final["mean"] <= self.task["MAX_MEAN"]
                                  and final["worst_group"] <= self.task["MAX_GROUP"]
                                  and final["mean"] <= base["mean"]))
        except runner.RunError as exc:
            result["error"] = str(exc)
        save(self.root / "validation.json", result)
        return result

    def export(self, dest):
        record = self.frozen()
        result = read(self.root / "validation.json")
        if not result["passed"] or result["frozen"] != record:
            raise ValueError("Export requires successful validation of this frozen candidate")
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "solver.py").write_text(self.source(record["id"]), encoding="utf-8")
        save(dest / "manifest.json", dict(config=self.cfg, candidate=self.rows[record["id"]],
                                          validation=result, scope=self.task["SCOPE"]))
        return dict(path=str(dest), sha256=digest(dest / "solver.py"))
