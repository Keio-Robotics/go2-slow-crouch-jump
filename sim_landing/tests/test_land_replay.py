"""CPU checks of replay timing, mapping, and supported spawn geometry."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from go2_land.replay import Replay, SDK_NAMES, sdk_to_asset, spawn_distance, warp_time


class LandReplayTests(unittest.TestCase):
    def test_joint_mapping_uses_names_for_arbitrary_asset_order(self):
        names = list(reversed(SDK_NAMES))
        indices = sdk_to_asset(names)
        self.assertEqual([SDK_NAMES[i] for i in indices], names)
        q = np.arange(24).reshape(2, 12)
        np.testing.assert_array_equal(q[:, indices], q[:, ::-1])
        asset = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf")
                 for leg in ("FL", "FR", "RL", "RR")]
        self.assertEqual([SDK_NAMES[i] for i in sdk_to_asset(asset)], asset)

    def test_unknown_missing_or_duplicate_asset_joints_are_rejected(self):
        for names in (SDK_NAMES[:-1], SDK_NAMES + ("other",),
                      SDK_NAMES[:-1] + (SDK_NAMES[0],), SDK_NAMES[:-1] + ("calf",)):
            with self.assertRaises(ValueError):
                sdk_to_asset(names)

    def test_warp_stretches_only_crouch_and_scales_velocity(self):
        tr, rate = warp_time(np.array([0., .3, .6, 1.4]), 3., .2)
        np.testing.assert_allclose(tr, [0., .1, .2, 1.])
        np.testing.assert_allclose(rate, [1/3, 1/3, 1, 1])
        tr, rate = warp_time([.8, .8, .8], [1., 3., 5.], .2)
        np.testing.assert_allclose(tr, [.8, .4, .16])
        np.testing.assert_allclose(rate, [1, 1, .2])
        for bad in (0, .9, np.nan, np.inf):
            with self.assertRaises(ValueError):
                warp_time(.1, bad, .2)

    def test_hold_and_thrust_duration_invariant_under_stretch(self):
        for stretch in (1., 3., 5.):
            elapsed = .2 * stretch + np.array([0., .8, 1.1])
            tr, _ = warp_time(elapsed, stretch, .2)
            np.testing.assert_allclose(tr, [.2, 1., 1.3])

    def test_spawn_supports_front_and_clears_rear_at_jitter_extremes(self):
        d = spawn_distance(.5, .17, .19)
        for jitter in (-.03, .03):
            distance = d + jitter
            self.assertGreaterEqual(distance - .17 + 1e-12, .02)
            self.assertGreaterEqual(.5 - distance - .19 + 1e-12, .01)
        self.assertAlmostEqual(spawn_distance(), .255)

    def test_infeasible_spawn_and_nonfinite_geometry_are_rejected(self):
        for kwargs in ({"travel": .2}, {"travel": float("nan")}, {"front_extent": -.1},
                       {"jitter": float("inf")}):
            with self.assertRaises(ValueError):
                spawn_distance(**kwargs)

    def test_recorded_dq_and_quasistatic_feedforward_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.npz"
            t = np.arange(101) * .02
            q = np.tile(t[:, None], (1, 12))
            dq = np.zeros_like(q)
            dq[t >= 1.2] = 4.
            dq[t < .2] = 2.
            np.savez(path, t=t, q=q, dq=dq, tau=np.full_like(q, 7.), i_crouch_end=10,
                     tau_stand=np.full(12, 2.), tau_hold=np.full(12, 6.))
            replay = Replay(path)
            self.assertAlmostEqual(replay.thrust_time, 1.2)
            q, dq, ff = replay.sample([.3, 1.6], [3., 3.])
            np.testing.assert_allclose(q[0], .1)
            np.testing.assert_allclose(dq[0], 2/3)
            np.testing.assert_allclose(ff[0], 4.)
            np.testing.assert_allclose(q[1], 1.2)
            np.testing.assert_allclose(dq[1], 4.)
            np.testing.assert_allclose(ff[1], 7.)
            self.assertAlmostEqual(replay.thrust_elapsed(3), 1.6)
            # Stretch 1 must be the recording, including during the crouch.
            _, _, ff = replay.sample([.1, .1], [1., 3.])
            np.testing.assert_allclose(ff[0], 7.)
            np.testing.assert_allclose(ff[1], 2. + (6. - 2.) / 6.)
            _, _, ff = replay.sample(.1, 1.)
            np.testing.assert_allclose(ff, 7.)

    def test_nonfinite_timestamps_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.npz"
            np.savez(path, t=[0., .2, np.inf], q=np.zeros((3, 12)),
                     dq=np.zeros((3, 12)), tau=np.zeros((3, 12)),
                     tau_stand=np.zeros(12), tau_hold=np.zeros(12), i_crouch_end=1)
            with self.assertRaisesRegex(ValueError, "timestamps"):
                Replay(path)


if __name__ == "__main__":
    unittest.main()
