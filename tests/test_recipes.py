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
            target = Path(temp) / "scene.npz"
            target.write_bytes(b"corrupt asset")
            with self.assertRaisesRegex(ValueError, "Unexpected content"):
                fetch(Path(temp), {target.name: ("unused", "incorrect")})
            self.assertEqual(target.read_bytes(), b"corrupt asset")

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
        self.assertEqual({r[0] for r in hold}, set(pen.GROUPS))
        for group in pen.GROUPS:
            seeds = [pen.identity(r) for r in hold if r[0] == group]
            self.assertEqual([pen.identity(r) for r in hold[:3]], seeds)
            self.assertTrue(set(seeds).isdisjoint(map(pen.identity, dev)))

    def test_scene_is_only_asset_and_drive_starts_random(self):
        from heuristic import pen
        import numpy as np
        self.assertEqual(list(pen.FILES), ["scene.npz"])
        limits = np.tile([-.5, .5], (22, 1))
        def draw(seed):
            return pen.gesture(pen.random_drive(np.random.default_rng(seed)), limits)
        a, b = draw(10), draw(11)
        self.assertTrue(np.array_equal(a, draw(10)))
        self.assertFalse(np.array_equal(a, b))
        self.assertLessEqual(abs(a).max(), .5)

    def test_survivors_are_distinct_after_clipping(self):
        from heuristic import pen
        import numpy as np
        x = np.zeros((20, 22))
        plans = [x, -x, np.ones_like(x), x.copy()]
        self.assertEqual(pen.distinct_indices(plans, [1, 0, 3, 2], 2), [1, 2])
        with self.assertRaisesRegex(ValueError, "collapsed"):
            pen.distinct_indices(plans, range(4), 3)

    def test_projected_area_without_rotation_is_not_enough(self):
        from heuristic import pen
        from math import tau
        self.assertFalse(pen.rotation_passes(True, 13*tau, .1*tau))
        self.assertFalse(pen.rotation_passes(False, 11*tau, 11*tau))
        self.assertFalse(pen.rotation_passes(True, -11*tau, 11*tau))
        self.assertTrue(pen.rotation_passes(True, -10*tau, -12*tau))

    def test_policy_returns_single_observation_plan(self):
        from heuristic import pen
        import numpy as np
        a, b = np.zeros((4,22)), np.ones((5,22))
        solver = pen.policy(a, (1, .5, b))
        eyes = [[0]*6, [1]*6]
        plans, _ = run(solver, eyes, 5, 128)
        self.assertEqual(plans, [a.tolist(), b.tolist()])
        check = solver.replace("def play(eye):", "def play(eye, solve=solve):")
        out, _ = run(check + "\nsolve = play\n", eyes, 5, 128)
        self.assertEqual(out, [[[], plan] for plan in plans])

    def test_observation_rule_is_fitted_from_scores(self):
        from heuristic import pen
        import numpy as np
        eyes = np.zeros((8, 6))
        eyes[4:, 2] = 1
        data = np.zeros((2, 8, 4))
        data[0, :4] = data[1, 4:] = 1
        self.assertEqual(pen.fit_branch(eyes, data), (2, .5, 0, 1))

    def test_bad_plan_rejected_before_simulation(self):
        from heuristic import pen
        task = {"batch_loss": lambda c, p: pen.batch_loss(c, p, Path("."))}
        for plan in ([], [48, []], [[0]*21], [[9]*22], [[0]*22]*65):
            with self.assertRaises(RunError):
                score(task, [("16mm", [], (42, False))], [plan])
