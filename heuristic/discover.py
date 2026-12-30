"""End-to-end recipes using the same ledger, sandbox and one-shot validation as custom tasks."""
from collections import Counter
import importlib
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from .experiment import digest, experiment, init, save


def fetch(assets, files):
    assets.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in files.items():
        path = assets / name
        if path.exists():
            if digest(path) != checksum:
                raise ValueError(f"Unexpected content in {path}. Supply a clean --assets directory.")
            continue
        print(f"Downloading {name}", file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(dir=assets) as temp:
            tmp = Path(temp) / name
            with urllib.request.urlopen(url, timeout=60) as stream:
                tmp.write_bytes(stream.read(16 * 1024**2))
            if digest(tmp) != checksum:
                raise ValueError(f"Download checksum mismatch: {name}")
            tmp.replace(path)


def trial(exp, source, hypothesis, parent):
    row = exp.trial(source, hypothesis, parent)
    if row["status"] != "ok":
        raise ValueError(row["error"])
    print(f"dev {row['id']}: {hypothesis}, error={row['mean']:.4f}, bytes={row['bytes']}",
          file=sys.stderr, flush=True)
    return row


def task_source(recipe, assets, drops):
    # Pin the installed adapter, dependencies and external files in the task snapshot.
    return f'''from pathlib import Path
from functools import partial
from heuristic import {recipe.__name__.split('.')[-1]} as adapter
from heuristic.experiment import digest

assets = Path({str(assets)!r})
if digest(Path(adapter.__file__)) != {digest(Path(recipe.__file__))!r}:
    raise ValueError("Recipe changed")
if adapter.versions() != {recipe.versions()!r}:
    raise ValueError("Recipe dependencies changed")
for name, (_, checksum) in adapter.FILES.items():
    if digest(assets / name) != checksum:
        raise ValueError(f"Asset changed: {{name}}")
cases = partial(adapter.cases, assets=assets, trials={drops})
if hasattr(adapter, "batch_loss"):
    batch_loss = partial(adapter.batch_loss, assets=assets)
    identity = adapter.identity
    BATCH = adapter.BATCH
    VERIFY_ORDER = True
else:
    loss = adapter.loss
BINARY_LOSS = True
MAX_MEAN, MAX_GROUP, SCOPE = adapter.MAX_MEAN, adapter.MAX_GROUP, adapter.SCOPE
'''


def discover(problem, root, assets, seed, drops, generations=36):
    if problem == "pen" and generations < 2:
        raise ValueError("Need at least two generations")
    if problem not in ("pen", "mnist") or not 1 <= drops <= 1024 or seed < 0:
        raise ValueError("Expected mnist or pen, 1..1024 drops and a nonnegative seed")
    if root.exists():
        raise FileExistsError(f"Use a fresh run directory: {root}")
    started = time.monotonic()
    try:
        recipe = importlib.import_module(f"heuristic.{problem}")
    except ImportError as exc:
        raise ValueError(f"Install the recipe dependencies: python -m pip install '.[{problem}]' ({exc})") from exc
    assets = assets.resolve()
    fetch(assets, recipe.FILES)
    with tempfile.TemporaryDirectory() as tmp:
        task = Path(tmp)
        (task / "task.py").write_text(task_source(recipe, assets, drops))
        (task / "baseline.py").write_text(recipe.baseline(assets))
        row = init(task, root, recipe.BUDGET, 120, 1024, seed)
    if row["status"] != "ok":
        raise ValueError(row["error"])
    with experiment(root) as exp:
        search_start = time.monotonic()
        options = {"generations": generations} if problem == "pen" else {}
        winner = recipe.search(exp, assets, trial, **options)
        search_seconds = time.monotonic() - search_start
        exp.freeze(winner)
        print(f"Frozen candidate {winner}. Evaluating holdout...", file=sys.stderr, flush=True)
        result = exp.validate()
        report = dict(problem=problem, selected=winner, passed=result["passed"],
                      search_seconds=round(search_seconds, 2), seed=seed,
                      trials=len(exp.rows), versions=recipe.versions(), scope=recipe.SCOPE,
                      files=recipe.FILES, bytes=exp.rows[winner]["bytes"],
                      seconds=round(time.monotonic() - started, 2))
        if problem == "pen":
            report.update(generations=generations, search_rollouts=generations*32*3+64+128+48*5+6*12+12*8,
                          initialization="random from joint ranges, no pretrained policy",
                          drops_per_group=drops)
        if "error" in result:
            report["error"] = result["error"]
        else:
            report["paired_groups"] = result["paired_groups"]
            for name in ("baseline", "candidate"):
                scores = result[name]
                report[name] = dict(n=scores["n"], scoring_ms=scores["scoring_ms"], success_rates={
                    k: round(1 - v, 6) for k, v in scores["groups"].items()})
                if problem == "pen":
                    report[name]["stages"] = {}
                    for group in recipe.GROUPS:
                        episodes = [x for x in scores["episodes"] if x["group"] == group]
                        report[name]["stages"][group] = dict(
                            n=len(episodes), touched=sum(e["touched"] for e in episodes),
                            retained=sum(e["failure"] in (None, "insufficient turns") for e in episodes),
                            max_net_turns=max(min(e["turns"], e["winding"]) for e in episodes),
                            failures=dict(Counter(e["failure"] for e in episodes if e["failure"])))
        if result["passed"]:
            report["export"] = exp.export(root / "export")
        save(root / "report.json", report)
        return report
