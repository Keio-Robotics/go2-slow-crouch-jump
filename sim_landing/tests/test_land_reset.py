"""CPU regression of success -> snapshot/log/curriculum, without physics."""
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


def load_env_without_isaac():
    class BaseEnv:
        def _reset_idx(self, ids):
            self.extras["log"] = {}
            self.episode_length_buf[ids] = 0
    shim = ModuleType("isaaclab.envs")
    shim.ManagerBasedRLEnv = BaseEnv
    spec = importlib.util.spec_from_file_location(
        "go2_land._env_cpu_test", Path(__file__).resolve().parents[1] / "go2_land/env.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {shim.__name__: shim}):
        spec.loader.exec_module(module)
    return module.Go2LandEnv


Env = load_env_without_isaac()


def fixture():
    env = Env.__new__(Env)
    env.device, env.physics_dt = "cpu", .005
    env.episode_length_buf = torch.tensor([200, 200, 200])
    env.reset_buf = torch.ones(3, dtype=torch.bool)
    env.cfg = SimpleNamespace(auto_reset=True, curriculum_enabled=True, use_cache=True, pinned_height=None)
    s = env.land = SimpleNamespace(stable_achieved=torch.tensor([True, True, False]),
        failed=torch.tensor([False, True, False]), cap=torch.zeros(3, dtype=torch.bool),
        finished=torch.zeros(3, dtype=torch.bool), last_episode={})
    def snapshot(ids):
        s.last_episode = {key: torch.zeros(3) for key in (
            "four_feet_fraction", "max_stable_s", "final_height_m", "final_lin_speed",
            "final_ang_speed", "policy_saturated_fraction", "final_tilt_rad", "flight_s",
            "max_nose_down_rad", "rear_air_s", "peak_front_calf_ratio", "peak_rear_calf_ratio",
            "handover_delay_s")}
        s.last_episode["landed"] = torch.ones(3, dtype=torch.bool)
    s.snapshot = Mock(side_effect=snapshot)
    def reset(ids):
        for key in ("stable_achieved", "failed", "finished"):
            getattr(s, key)[ids] = False
    s.reset = Mock(side_effect=reset)
    terrain = SimpleNamespace(terrain_levels=torch.tensor([0, 2, 0]))
    def update(ids, up, down):
        terrain.terrain_levels[ids] = (terrain.terrain_levels[ids] + up.long() - down.long()).clamp(0, 10)
    terrain.update_env_origins = Mock(side_effect=update)
    env.scene = SimpleNamespace(terrain=terrain, reset=Mock(), write_data_to_sim=Mock(), update=Mock())
    env.action_manager = SimpleNamespace(reset=Mock())
    env.sim = SimpleNamespace(forward=Mock(), step=Mock(side_effect=AssertionError("reset stepped physics")))
    env.cache = {row: {"q": torch.zeros(3, 12)} for row in range(11)}
    env._restore = Mock()
    env.extras = {"log": {}}
    return env


class LandingResetTests(unittest.TestCase):
    def test_success_is_logged_before_reset_and_promotes_only_valid_success(self):
        env = fixture()
        env._reset_idx(torch.arange(3))
        self.assertAlmostEqual(env.extras["log"]["Episode/success"].item(), 1/3, places=6)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [1, 1, 0])
        self.assertIn("Landing/max_stable_s", env.extras["log"])
        env.land.snapshot.assert_called_once()
        env.sim.step.assert_not_called()
        self.assertFalse(env.land.stable_achieved.any())

    def test_manual_reset_does_not_record_or_change_curriculum(self):
        env = fixture()
        env.reset_buf.zero_()
        env._reset_idx(torch.arange(3))
        env.land.snapshot.assert_not_called()
        env.scene.terrain.update_env_origins.assert_not_called()
        self.assertNotIn("Episode/success", env.extras["log"])

    def test_evaluation_preserves_first_episode_without_replaying_or_resnapshotting(self):
        env = fixture()
        env.cfg.auto_reset = False
        env._reset_idx(torch.arange(3))
        env._reset_idx(torch.arange(3))
        env.land.snapshot.assert_called_once()
        env.land.reset.assert_not_called()
        env._restore.assert_not_called()
        env.scene.terrain.update_env_origins.assert_not_called()


if __name__ == "__main__":
    unittest.main()
