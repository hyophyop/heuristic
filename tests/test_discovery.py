import json
import tempfile
import unittest
from pathlib import Path

from examples.formula.search import discover
from solver_discovery import runner
from solver_discovery.experiment import digest, experiment, frontier, init, read

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GOOD = (EXAMPLES / "formula/signed.py").read_text()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.dest = self.root.parent / "export"

    def start(self, name="formula", budget=4):
        row = init(EXAMPLES / name, self.root, budget, 3, 128, 42)
        self.assertEqual(row["status"], "ok", row.get("error"))
        return experiment(self.root)

    def test_discovery_and_export(self):
        best = discover(self.root)
        self.assertLess(best["mean"], 1e-10)
        self.assertGreater(best["parent"], 0)
        self.assertFalse((self.root / "attempt.json").exists())
        with experiment(self.root) as exp:
            self.assertEqual(len(exp.rows), 10)
            exp.freeze(best["id"])
        with experiment(self.root) as exp:
            with self.assertRaisesRegex(ValueError, "frozen"):
                exp.trial(GOOD, "late", 0)
            result = exp.validate()
            self.assertTrue(result["passed"])
            self.assertLess(result["paired_delta"], 0)
            self.assertNotEqual(result["cases_hash"], best["cases_hash"])
            with self.assertRaises(FileExistsError):
                exp.validate()
            exp.export(self.dest)
            self.assertEqual(digest(self.dest / "solver.py"), best["sha256"])
            self.assertEqual(read(self.dest / "manifest.json")["validation"], result)
            with self.assertRaises(FileExistsError):
                exp.export(self.dest)

    def test_scheduling(self):
        with self.start("scheduling") as exp:
            bad = exp.trial("def solve(x): return [0]", "invalid permutation", 0)
            self.assertEqual(bad["status"], "error")
            row = exp.trial((EXAMPLES / "scheduling/shortest.py").read_text(), "shortest", 0)
            self.assertEqual(row["mean"], 0)
            exp.freeze(row["id"])
            self.assertTrue(exp.validate()["passed"])

    def test_controller(self):
        with self.start("control") as exp:
            row = exp.trial((EXAMPLES / "control/feedback.py").read_text(), "higher gain", 0)
            exp.freeze(row["id"])
            self.assertTrue(exp.validate()["passed"])

    def test_failed_validation_blocks_export(self):
        with self.start() as exp:
            exp.freeze(0)
            self.assertFalse(exp.validate()["passed"])
            with self.assertRaisesRegex(ValueError, "successful validation"):
                exp.export(self.dest)

    def test_invalid_trial_consumes_budget(self):
        with self.start(budget=2) as exp:
            row = exp.trial("def solve(x): return 1/0", "bad", 0)
            self.assertEqual(row["status"], "error")
            self.assertEqual(frontier(exp.rows), [0])
            with self.assertRaisesRegex(ValueError, "successful"):
                exp.freeze(1)
            with self.assertRaisesRegex(ValueError, "budget"):
                exp.trial(GOOD, "extra", 0)

    def test_tampered_source(self):
        with self.start() as exp:
            exp.trial(GOOD, "correct", 0)
            exp.freeze(1)
            (self.root / "candidates/1.py").write_text("raise RuntimeError")
            with self.assertRaisesRegex(ValueError, "Candidate changed"):
                exp.validate()

    def test_changed_config(self):
        with self.start():
            pass
        (self.root / "config.json").write_text(json.dumps({"budget": 999}))
        with self.assertRaisesRegex(ValueError, "Configuration changed"), experiment(self.root):
            pass

    def test_frontier(self):
        data = [dict(id=i, mean=a, worst_group=a, bytes=b, batch_ms=1, status="ok")
                for i, (a, b) in enumerate([(1, 9), (3, 6), (3, 7)])]
        self.assertEqual(frontier(data), [0, 1])


class SandboxTests(unittest.TestCase):
    def test_no_project_files_or_host_environment(self):
        source = """
import os
def solve(x):
    return [os.path.exists(x), os.getenv("HOME"), os.path.exists("/proc")]
"""
        result, _ = runner.run(source, [str(Path(__file__).resolve())], 3, 128)
        self.assertEqual(result, [[False, None, False]])

    def test_limits(self):
        for expr in ["float('nan')", "'x' * 2000000", "'x' * 500000000",
                     "open('/output','w')", "__import__('time').sleep(4)"]:
            with self.subTest(expr=expr), self.assertRaises(runner.RunError):
                runner.run(f"def solve(x): return {expr}", [0], 1, 128)
