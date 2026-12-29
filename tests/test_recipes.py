"""Fast, network-free checks. Install .[mnist,pen] to enable both adapters."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from heuristic.cli import parser
from heuristic.discover import fetch
from heuristic.experiment import score
from heuristic.runner import RunError, run


class RecipeContract(unittest.TestCase):
    def test_cli(self):
        for name in ("mnist", "pen"):
            opts = parser().parse_args(["discover", name, "runs/example"])
            self.assertEqual(opts.problem, name)
            self.assertEqual(opts.run, Path("runs/example"))

    def test_bad_cache_never_executes_or_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "policy.txt"
            target.write_bytes(b"not a policy")
            with self.assertRaisesRegex(ValueError, "Unexpected content"):
                fetch(Path(temp), {target.name: ("unused", "incorrect")})
            self.assertEqual(target.read_bytes(), b"not a policy")

    def test_bad_download_does_not_pollute_cache(self):
        import io
        with tempfile.TemporaryDirectory() as temp:
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    fetch(Path(temp), {"scene": ("unused", "incorrect")})
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_batch_scorer(self):
        task = {"batch_loss": lambda cases, outputs: ([0, 1], ["ok", "miss"])}
        result = score(task, [("a", 2, 7), ("b", 3, 8)], [7, 9])
        self.assertEqual(result["mean"], .5)
        self.assertEqual(result["episodes"], ["ok", "miss"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "install .[mnist]")
class DigitTests(unittest.TestCase):
    def test_compiled_weights_match_training(self):
        from heuristic import mnist
        import numpy as np
        rng = np.random.default_rng(91)
        images = rng.integers(0, 256, (25, 28, 28), dtype=np.uint8)
        for levels in (7, 127):
            weights = rng.integers(-levels, levels+1, (10, 128))
            expected = (mnist.features(images, 4, 8) @ weights.T).argmax(axis=1)
            solver = mnist.classifier(4, 8, weights, levels)
            values, _ = run(solver, images.reshape(-1, 784).tolist(), 5, 128)
            self.assertEqual(values, expected.tolist())

    def test_reject_invalid_output(self):
        from heuristic import mnist
        for value in (-1, 10, True, None, [2]):
            with self.assertRaises(ValueError):
                mnist.loss([], 2, value)

    def test_shift_with_no_wraparound(self):
        from heuristic import mnist
        import numpy as np
        images = np.zeros((1, 28, 28), dtype=np.uint8)
        images[0, 0, [1, 27]] = 1
        with patch.object(mnist, "dataset", return_value=(images, [1])):
            rows = list(mnist.cases("holdout", 0, None, 1))
        self.assertEqual([r[0] for r in rows], ["clean", "right1"])
        decoded = mnist.base64.b64decode(rows[1][1])
        self.assertEqual((decoded[2], sum(decoded)), (1, 1))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "install .[pen]")
class PenTests(unittest.TestCase):
    def test_no_thick_pen_in_development(self):
        from heuristic import pen
        with patch.object(pen, "plant", return_value=(None,)), patch.object(
            pen, "release", return_value=(None, [0]*6)
        ):
            dev = list(pen.cases("dev", 5, Path("."), 3))
            hold = list(pen.cases("holdout", 5, Path("."), 3))
        self.assertEqual({r[0] for r in dev}, {"16mm"})
        self.assertEqual({r[0] for r in hold}, {"16mm", "17.6mm"})
        seeds = [r[2][0] for r in hold]
        self.assertEqual(seeds[:3], seeds[3:])
        self.assertTrue(set(seeds).isdisjoint(r[2][0] for r in dev))

    def test_policy_returns_single_observation_plan(self):
        from heuristic import pen
        table = [[k/10]*22 for k in range(8)]
        solver = pen.policy(table, 6)
        plans, _ = run(solver, [[0]*6], 5, 128)
        self.assertEqual(plans, [[6, table]])
        # Test the exported play interface in isolation.
        check = solver.replace("def play(eye):", "def play(eye, solve=solve):")
        out, _ = run(check + "\nsolve = play\n", [[0]*6], 5, 128)
        self.assertEqual(out[0][1], [table[((6+i) % 48)//6] for i in range(48)])

    def test_bad_plan_rejected_before_simulation(self):
        from heuristic import pen
        task = {"batch_loss": lambda c, p: pen.batch_loss(c, p, Path("."))}
        for plan in ([], [48, []], [1, [[0]*21]*8], [0, [[9]*22]*8]):
            with self.assertRaises(RunError):
                score(task, [("16mm", [], (42, False))], [plan])
