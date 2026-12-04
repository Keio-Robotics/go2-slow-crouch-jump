"""CPU landing-gate checks using the real state implementation and tiny mocks."""
import math
from types import SimpleNamespace
import unittest
import torch

from go2_land.replay import SDK_NAMES, EDGE_X
from go2_land.state import LandingState


class Scene(dict):
    pass


def fixture():
    roots = torch.zeros(1, 7)
    roots[:, 0], roots[:, 2], roots[:, 6] = EDGE_X + .3, .32, 1
    feet = torch.zeros(1, 4, 7)
    feet[:, :, 0] = EDGE_X + .2
    feet[:, :, 6] = 1
    raw = torch.zeros(1, 5, 3)
    robot = SimpleNamespace(joint_names=list(SDK_NAMES),
        find_bodies=lambda names, preserve_order=False: (list(range(4)), list(names)),
        root_physx_view=SimpleNamespace(get_root_transforms=lambda: roots, get_link_transforms=lambda: feet),
        data=SimpleNamespace(applied_torque=torch.zeros(1, 12), computed_torque=torch.zeros(1, 12),
            body_pos_w=feet[:, :, :3], root_pos_w=roots[:, :3],
            root_lin_vel_w=torch.zeros(1, 3), root_ang_vel_w=torch.zeros(1, 3)))
    def sensor_find(names, preserve_order=False):
        return ([0], ["base"]) if names == "base" else ([1, 2, 3, 4], names)
    sensor = SimpleNamespace(find_bodies=sensor_find,
        contact_physx_view=SimpleNamespace(get_net_contact_forces=lambda dt: raw))
    scene = Scene(robot=robot)
    scene.sensors = {"contact_forces": sensor}
    scene.env_origins = torch.tensor([[0., 0., .3]])
    env = SimpleNamespace(scene=scene, device="cpu", num_envs=1, physics_dt=.005, step_dt=.02,
        cfg=SimpleNamespace(contact_threshold=5., decimation=4, stand_height=.32, success_height_tolerance=.06))
    state = LandingState(env)
    env.land = state
    state.track[:] = True
    state.switched[:] = True  # fixture starts at a zero-delay policy switch
    return state, roots, feet, raw, robot


class LandingStateTests(unittest.TestCase):
    def test_lower_touchdown_and_one_second_of_continuous_stability(self):
        s, _, _, raw, _ = fixture()
        for _ in range(20):
            s.sample_physics()
        raw[:, 1:, 2] = 30
        s.sample_physics()
        self.assertTrue(s.first_touchdown_lower.item())
        self.assertTrue(s.cleared_edge.item())
        self.assertAlmostEqual(s.flight_s.item(), .105, places=6)
        for _ in range(49):
            s.update()
        self.assertFalse(s.stable_achieved.item())
        s.update()
        self.assertTrue(s.stable_achieved.item())

    def test_motion_resets_stability_and_failure_overrides_latched_success(self):
        s, _, _, raw, robot = fixture()
        raw[:, 1:, 2] = 30
        s.sample_physics()
        for _ in range(40):
            s.update()
        robot.data.root_lin_vel_w[:, 0] = .16
        s.update()
        self.assertEqual(s.stable_s.item(), 0)
        robot.data.root_lin_vel_w.zero_()
        for _ in range(50):
            s.update()
        self.assertTrue(s.stable_achieved.item())
        raw[:, 0, 2] = 2
        s.sample_physics()
        s.snapshot(torch.tensor([0]))
        self.assertFalse(s.last_episode["success"].item())
        self.assertEqual(s.completed.item(), 1)

    def test_upright_crouch_does_not_count_as_standing(self):
        s, roots, _, raw, _ = fixture()
        raw[:, 1:, 2] = 30
        roots[:, 2] = .20
        s.sample_physics()
        for _ in range(60):
            s.update()
        self.assertFalse(s.stable_achieved.item())
        roots[:, 2] = .32
        for _ in range(50):
            s.update()
        self.assertTrue(s.stable_achieved.item())

    def test_policy_load_window_excludes_replay_and_reset_clears_metrics(self):
        s, _, _, raw, robot = fixture()
        s.track[:] = False  # replay samples still contribute whole-episode loads
        robot.data.computed_torque[:] = 30
        robot.data.applied_torque[:] = 23.7
        s.sample_physics()
        s.track[:] = True
        robot.data.computed_torque.zero_()
        robot.data.applied_torque.zero_()
        raw[:, 1:, 2] = 30
        s.sample_physics()
        for _ in range(60):
            s.update()
        s.snapshot(torch.tensor([0]))
        self.assertEqual(s.last_episode["policy_saturated_fraction"].item(), 0)
        self.assertAlmostEqual(s.last_episode["saturated_fraction"].item(), .5)
        self.assertEqual(s.last_episode["four_feet_fraction"].item(), 1)
        self.assertEqual(s.last_episode["final_foot_contacts"].item(), 4)
        self.assertGreater(s.last_episode["max_stable_s"].item(), 1)
        s.reset(torch.tensor([0]))
        self.assertEqual(s.max_stable_s.item(), 0)
        self.assertEqual(s.policy_physics_steps.item(), 0)

    def test_box_contact_after_initial_lower_touchdown_is_failure(self):
        s, _, feet, raw, _ = fixture()
        raw[:, 1:3, 2] = 30  # front feet first, rear feet still above box
        feet[:, 2:, 0] = EDGE_X - .1
        feet[:, 2:, 2] = .32
        s.sample_physics()
        self.assertTrue(s.first_touchdown_lower.item())
        self.assertFalse(s.cleared_edge.item())
        self.assertFalse(s.failed.item())
        raw[:, 3:, 2] = 30
        s.sample_physics()
        self.assertTrue(s.box_landing.item())
        self.assertTrue(s.failed.item())

    def test_zero_height_still_uses_edge_and_tilt_is_latched_at_physics_rate(self):
        s, roots, feet, raw, _ = fixture()
        s.env.scene.env_origins[:, 2] = 0
        feet[:, :, 0] = EDGE_X - .1
        raw[:, 1:, 2] = 30
        s.sample_physics()
        self.assertFalse(s.first_touchdown_lower.item())
        s.reset(torch.tensor([0]))
        s.track[:] = True
        raw.zero_()
        roots[:, 3], roots[:, 6] = math.sin(math.radians(61)/2), math.cos(math.radians(61)/2)
        s.sample_physics()
        roots[:, 3], roots[:, 6] = 0, 1
        s.sample_physics()
        self.assertTrue(s.failed.item())
        self.assertGreater(s.max_tilt.item(), math.pi/3)

    def test_physics_load_peaks_and_saturation_survive_snapshot(self):
        s, _, _, raw, robot = fixture()
        robot.data.computed_torque[:] = 30
        robot.data.applied_torque[:] = 23.7
        raw[:, 1:, 2] = 200
        s.begin_step()
        s.sample_physics()
        robot.data.computed_torque.zero_()
        robot.data.applied_torque.zero_()
        raw.zero_()
        s.sample_physics()
        s.snapshot(torch.tensor([0]))
        self.assertAlmostEqual(s.last_episode["saturated_fraction"].item(), .5)
        self.assertEqual(s.last_episode["peak_foot_force"].item(), 200)
        self.assertAlmostEqual(s.last_episode["peak_torque"].max().item(), 23.7, places=5)


if __name__ == "__main__":
    unittest.main()
