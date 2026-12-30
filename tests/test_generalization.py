import unittest

from heuristic import runner
from heuristic.cli import compact
from heuristic.experiment import check_disjoint, grouped_comparison, run_checked


class GeneralizationTests(unittest.TestCase):
    def test_partial_overlap_across_conditions(self):
        dev = [("normal", [0], 10), ("normal", [1], 11)]
        final = [("thick", [2], 11), ("thick", [3], 12)]
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_disjoint(dev, final, lambda case: case[2])

    def test_paired_summary(self):
        cases = [("a", i, i) for i in range(4)] + [("b", 0, 0)]
        r = grouped_comparison(cases, [1, 1, 1, 0, 0], [0, 0, 1, 1, 0])
        self.assertEqual((r["a"]["wins"], r["a"]["losses"]), (2, 1))
        self.assertEqual(r["a"]["loss_delta"], -.25)
        self.assertEqual(r["b"]["n"], 1)
        self.assertLess(r["b"]["delta_interval"][0], 0)

        self.assertEqual(compact({"losses": [0, 1], "paired_groups": r}), {"paired_groups": r})

    def test_batch_state_rejected(self):
        with self.assertRaisesRegex(runner.RunError, "order"):
            run_checked("import itertools\nsolve = lambda x, c=itertools.count(): next(c)",
                        [1, 2, 3], 5, 128, 3, True)
        predictions, _ = run_checked("def solve(x): return x+1", [2, 5, 6], 5, 128, 2, True)
        self.assertEqual(predictions, [3, 6, 7])


class RealSceneTests(unittest.TestCase):
    """Use the verified local physical asset when available, without downloading anything."""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        from pathlib import Path
        from heuristic.experiment import digest
        if not importlib.util.find_spec("mujoco"):
            raise unittest.SkipTest("install .[pen]")
        from heuristic import pen
        cls.pen = pen
        cls.assets = Path.home() / ".cache/heuristic"
        cls.path = cls.assets / "scene.npz"
        if not cls.path.exists():
            raise unittest.SkipTest("requires cached scene")
        if digest(cls.path) != pen.FILES["scene.npz"][1]:
            raise RuntimeError("unexpected simulation asset")

    def test_condition_changes_are_isolated(self):
        from numpy.testing import assert_allclose
        normal, thick, heavy, friction, camera = (
            self.pen.plant(self.path, group)[0] for group in self.pen.GROUPS)
        self.assertAlmostEqual(thick.geom_size[-1, 0] / normal.geom_size[-1, 0], 1.1, places=5)
        self.assertAlmostEqual(heavy.body_mass[-1] / normal.body_mass[-1], 1.1)
        self.assertAlmostEqual(friction.geom_friction[3, 0] / normal.geom_friction[3, 0], .85)
        assert_allclose(normal.body_mass, camera.body_mass)
        assert_allclose(normal.geom_friction, camera.geom_friction)
        normal_state, eye = self.pen.release(normal, 77)
        noisy_state, noisy_eye = self.pen.release(camera, 77, 2.)
        assert_allclose(normal_state.qpos, noisy_state.qpos)
        self.assertNotEqual(eye, noisy_eye)

    def test_prior_episode_does_not_change_release_or_trajectory(self):
        plan = [[0.] * 22]
        job = (self.path, (13, "16mm"), plan)
        first = self.pen.simulate(job)
        self.pen.simulate((self.path, (11, "16mm"), [[.15] * 22]))
        self.assertEqual(first, self.pen.simulate(job))
        self.assertIsNotNone(first["failure"])

    def test_training_and_scoring_do_not_read_other_files(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from heuristic.discover import fetch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scene.npz").symlink_to(self.path)
            with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
                fetch(root, self.pen.FILES)
                rng = self.pen.np.random.default_rng(1)
                model = self.pen.plant(root / "scene.npz", "16mm")[0]
                drive = self.pen.random_drive(rng)
                table = self.pen.gesture(drive, model.jnt_range[:22])
                metrics = self.pen.probe((root / "scene.npz", table, 17, 60))
                self.assertEqual(len(metrics), 4)
                self.assertTrue(self.pen.np.all(self.pen.np.isfinite(metrics)))
                self.assertEqual([f.name for f in root.iterdir()], ["scene.npz"])
