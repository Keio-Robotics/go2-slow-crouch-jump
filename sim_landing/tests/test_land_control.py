"""CPU checks for landing commands and the tilted-heap reward regression."""
import importlib.util
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from go2_land.control import landing_target, pd_effort


def load_mdp_without_isaac():
    # Only the Isaac action base is replaced; reward and apply_actions below
    # execute the production module, not a second copy of their logic.
    shim = ModuleType("isaaclab.envs.mdp.actions.joint_actions")
    shim.JointPositionAction = type("JointPositionAction", (), {
        "processed_actions": property(lambda self: self._processed_actions)})
    spec = importlib.util.spec_from_file_location(
        "go2_land._mdp_cpu_test", Path(__file__).resolve().parents[1] / "go2_land/mdp.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {shim.__name__: shim}):
        spec.loader.exec_module(module)
    return module


mdp = load_mdp_without_isaac()


class LandingControlTests(unittest.TestCase):
    def test_handover_is_preserved_then_zero_action_reaches_default_pose(self):
        handover = torch.tensor([[1., -1.], [.5, -.5], [.2, -.2]])
        default = torch.zeros_like(handover)
        limits = torch.tensor([[[-2., 2.], [-2., 2.]]]).repeat(3, 1, 1)
        target = landing_target(handover, default, torch.tensor([0., .05, .10]), .10, limits)
        torch.testing.assert_close(target[0], handover[0])
        torch.testing.assert_close(target[1], handover[1] / 2)
        torch.testing.assert_close(target[2], default[2])
        # Async reset ages blend independently; no global replay clock is used.
        target = landing_target(handover, default, torch.ones(3), 0, limits)
        torch.testing.assert_close(target, default)

    def test_extreme_residuals_cannot_command_past_soft_limits(self):
        limits = torch.tensor([[[-.5, .5], [-2., -1.]]])
        target = landing_target(torch.tensor([[0., -1.5]]), torch.tensor([[100., -100.]]),
                                torch.tensor([1.]), .1, limits)
        torch.testing.assert_close(target, torch.tensor([[.5, -2.]]))
        effort = pd_effort(target, target, torch.tensor([[2., -2.]]), 60., 3.)
        torch.testing.assert_close(effort, torch.tensor([[-6., 6.]]))

    def test_actual_action_uses_training_gains_and_preserves_replay_hold(self):
        action = mdp.LandingAction()
        action._joint_ids = slice(None)
        action._processed_actions = torch.zeros(1, 2)
        captured = []
        data = SimpleNamespace(joint_pos=torch.tensor([[.2, -.2]]), joint_vel=torch.tensor([[1., -1.]]),
            soft_joint_pos_limits=torch.tensor([[[-1., 1.], [-1., 1.]]]))
        action._asset = SimpleNamespace(data=data, set_joint_effort_target=lambda effort, **kw: captured.append(effort))
        action._env = SimpleNamespace(cfg=SimpleNamespace(policy_kp=60., policy_kd=3., handover_blend_s=.1),
            handover_pose=torch.tensor([[.3, -.3]]), episode_length_buf=torch.tensor([0]),
            step_dt=.02, hold_replay_pose=False, debug_dump=None)
        action._env.delayed_replay = lambda: None
        action._env.land = SimpleNamespace(
            policy_age=lambda: action._env.episode_length_buf * action._env.step_dt)
        action.apply_actions()
        torch.testing.assert_close(captured[-1], torch.tensor([[3., -3.]]))
        action._env.episode_length_buf[:] = 5
        action.apply_actions()
        torch.testing.assert_close(captured[-1], torch.tensor([[-15., 15.]]))
        action._env.hold_replay_pose = True
        action.apply_actions()
        torch.testing.assert_close(captured[-1], torch.tensor([[3., -3.]]))


class LandingRewardTests(unittest.TestCase):
    def fixture(self):
        self.touch = torch.ones(1, 4, dtype=torch.bool)
        state = SimpleNamespace(track=torch.tensor([True]), switched=torch.tensor([True]),
            failed=torch.tensor([False]), tilt=torch.tensor([0.]), contacts=lambda: self.touch)
        robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0., 0., .32]]),
            root_lin_vel_w=torch.zeros(1, 3), root_ang_vel_w=torch.zeros(1, 3),
            root_ang_vel_b=torch.zeros(1, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]])))
        return SimpleNamespace(land=state, scene={"robot": robot}, cfg=SimpleNamespace(stand_height=.32))

    def test_same_height_stationary_heap_cannot_collect_full_landing_rewards(self):
        env = self.fixture()
        healthy = {term: mdp.reward(env, term).item() for term in ("upright", "height", "linear", "feet")}
        env.land.tilt[:] = math.radians(55)
        for term in healthy:
            self.assertLess(mdp.reward(env, term).item(), .05 * healthy[term])
        env.land.tilt.zero_()
        env.scene["robot"].data.root_pos_w[:, 2] = .16
        for term in ("linear", "feet"):
            self.assertLess(mdp.reward(env, term).item(), .05 * healthy[term])

    def test_airborne_box_and_failure_gates_and_partial_support(self):
        env = self.fixture()
        for field in ("track", "switched", "failed"):
            original = getattr(env.land, field).clone()
            getattr(env.land, field).logical_not_()
            for term in ("upright", "height", "linear", "angular", "feet"):
                self.assertEqual(mdp.reward(env, term).item(), 0)
            getattr(env.land, field)[:] = original
        self.touch[:, 2:] = False
        partial = mdp.reward(env, "feet").item()
        self.touch[:] = True
        self.assertGreater(partial, 0)
        self.assertGreater(mdp.reward(env, "feet").item(), partial)

    def test_level_and_rate_penalties_grow_away_from_zero(self):
        env = self.fixture()
        data = env.scene["robot"].data
        self.assertEqual(mdp.reward(env, "level").item(), 0)
        levels = []
        for deg in (5, 10, 20):
            a = math.radians(deg)
            data.projected_gravity_b[:] = torch.tensor([[math.sin(a), 0., -math.cos(a)]])  # pitch
            levels.append(mdp.reward(env, "level").item())
        self.assertTrue(levels[0] < levels[1] < levels[2])
        data.projected_gravity_b[:] = torch.tensor([[0., math.sin(.2), -math.cos(.2)]])  # roll
        self.assertAlmostEqual(mdp.reward(env, "level").item(), .04, places=5)
        data.root_ang_vel_b[:] = torch.tensor([[1., 0., 2.]])
        self.assertAlmostEqual(mdp.reward(env, "roll_rate").item(), 1.)
        self.assertAlmostEqual(mdp.reward(env, "yaw_rate").item(), 4.)


if __name__ == "__main__":
    unittest.main()
