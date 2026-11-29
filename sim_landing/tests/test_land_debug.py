"""CPU checks of trace timing, state/command alignment, and durable NPZ schema."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from go2_land.debug import ReplayDebugDump
from go2_land.replay import SDK_NAMES
from go2_land import cli


def fixture():
    q = np.zeros((1, 12))
    dq = np.zeros_like(q)
    root = np.array([[1., 2., .4, 0., 0., 0., 1.]])  # PhysX xyzw
    view = SimpleNamespace(
        get_dof_positions=lambda: q, get_dof_velocities=lambda: dq,
        get_root_transforms=lambda: root, get_root_velocities=lambda: np.zeros((1, 6)),
        get_link_transforms=lambda: np.zeros((1, 4, 7)),
        get_dof_stiffnesses=lambda: np.zeros_like(q), get_dof_dampings=lambda: np.zeros_like(q),
        get_dof_armatures=lambda: np.ones_like(q) * .01,
        get_dof_max_forces=lambda: np.ones_like(q) * 23.7,
        get_dof_max_velocities=lambda: np.ones_like(q) * 30.1,
        get_dof_limits=lambda: np.zeros((1, 12, 2)),
        get_dof_friction_coefficients=lambda: np.zeros_like(q))
    data = SimpleNamespace(joint_pos=q, joint_vel=dq,
        computed_torque=np.zeros_like(q), applied_torque=np.zeros_like(q))
    robot = SimpleNamespace(joint_names=SDK_NAMES, root_physx_view=view, data=data)
    class Scene(dict):
        env_origins = np.zeros((1, 3))
    cfg = SimpleNamespace(trajectory_path="input.npz", crouch_stretch=1., pinned_height=0., settle_s=.3)
    s = SimpleNamespace(foot_ids=[0, 1, 2, 3], foot_forces_w=np.zeros((1, 4, 3)),
                        contacts=lambda: np.zeros((1, 4), dtype=bool), base_force=np.zeros(1))
    env = SimpleNamespace(num_envs=1, scene=Scene(robot=robot), order=np.arange(12),
                          physics_dt=.005, cfg=cfg, land=s)
    return env, robot


class ReplayDebugTests(unittest.TestCase):
    def test_commands_and_pre_post_state_survive_mutation_and_npz_roundtrip(self):
        env, r = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "trace.npz"
            dump = ReplayDebugDump(env, path)
            dump.capture_spawn()
            q_target, dq_target, ff = np.ones((1, 12)), np.zeros((1, 12)), np.ones((1, 12)) * 2
            for phase in ("settle", "replay", "hold"):
                torque = 60 * (q_target - r.data.joint_pos) + ff
                dump.begin_tick(phase, q_target, dq_target, ff, 60., 3., torque,
                                .2 if phase == "replay" else float("nan"))
                r.data.computed_torque[:] = torque
                r.data.applied_torque[:] = np.clip(torque, -23.7, 23.7)
                r.data.joint_pos[:] += .1
                env.land.foot_forces_w[:, :, 2] += 10
                dump.end_tick()
            q_target[:] = 99
            dump.save()
            with np.load(path, allow_pickle=False) as d:
                self.assertEqual(d["status"].item(), "complete")
                self.assertEqual(d["ticks"].item(), 3)
                self.assertEqual(d["phase"].tolist(), ["settle", "replay", "hold"])
                self.assertEqual(d["joint_names"].tolist(), list(SDK_NAMES))
                np.testing.assert_allclose(d["time"], [0, .005, .010])
                np.testing.assert_allclose(d["time_end"], [.005, .010, .015])
                np.testing.assert_allclose(d["q"][:, 0], [0, .1, .2])
                np.testing.assert_allclose(d["q_after"][:, 0], [.1, .2, .3])
                np.testing.assert_allclose(d["q_target"], 1.)
                np.testing.assert_allclose(d["computed_effort"],
                    d["kp"][:, None] * (d["q_target"] - d["q_control"]) + d["ff"])
                np.testing.assert_allclose(d["computed_torque"], d["computed_effort"])
                np.testing.assert_allclose(d["applied_torque"], 23.7)
                np.testing.assert_allclose(d["foot_forces_w"][:, :, 2], [[10]*4, [20]*4, [30]*4])
                np.testing.assert_allclose(d["spawn_base_quat"], [1, 0, 0, 0])
                np.testing.assert_allclose(d["joint_armature"], .01)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_partial_trace_is_saved_without_inventing_an_unfinished_tick(self):
        env, _ = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.npz"
            dump = ReplayDebugDump(env, path)
            z = np.zeros((1, 12))
            dump.begin_tick("settle", z, z, z, 60., 5., z)
            with self.assertRaises(RuntimeError):
                dump.begin_tick("settle", z, z, z, 60., 5., z)
            dump.save(status="error: partial trace")
            with np.load(path, allow_pickle=False) as d:
                self.assertEqual(d["ticks"].item(), 0)
                self.assertEqual(d["status"].item(), "error: partial trace")

    def test_parent_forwards_single_case_and_resolved_dump_path_without_isaac(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.npz"
            output = Path(tmp) / "report.json"
            calls = []
            def child(cmd, **kwargs):
                calls.append(cmd)
                # A tiny result is sufficient to verify parent transport and output handling.
                Path(cmd[cmd.index("--out") + 1]).write_text('{}')
                return SimpleNamespace(returncode=0)
            argv = ["check_land_replay.py", "--heights", "0.0", "--stretches", "1.0",
                    "--debug_dump", str(trace), "--out", str(output)]
            with patch("sys.argv", argv), patch.object(cli.subprocess, "run", side_effect=child), \
                    patch.object(cli, "table", return_value=""), contextlib.redirect_stdout(io.StringIO()):
                cli.main("check")
            self.assertEqual(len(calls), 1)
            cmd = calls[0]
            self.assertEqual(cmd[cmd.index("--debug_dump") + 1], str(trace.resolve()))
            self.assertEqual(cmd[cmd.index("--height") + 1], "0.0")
            self.assertEqual(cmd[cmd.index("--crouch_stretch") + 1], "1.0")
            self.assertTrue(output.exists())

    def test_debug_rejects_multiple_cases_or_robots_before_launch(self):
        for options in ([], ["--heights", "0", "--stretches", "1", "--num_envs", "2"]):
            argv = ["check_land_replay.py", "--debug_dump", "/tmp/unused.npz", *options]
            with patch("sys.argv", argv), patch.object(cli.subprocess, "run") as child, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main("check")
            self.assertEqual(error.exception.code, 2)
            child.assert_not_called()

    def test_default_pose_sanity_is_forwarded_without_loading_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sanity.json"
            calls = []
            def child(cmd, **kwargs):
                calls.append(cmd)
                Path(cmd[cmd.index("--out") + 1]).write_text('{}')
                return SimpleNamespace(returncode=0)
            argv = ["check_land_replay.py", "--controller", "default-pose", "--heights", "0",
                    "--stretches", "1,3", "--num_envs", "8", "--out", str(output)]
            with patch("sys.argv", argv), patch.object(cli.subprocess, "run", side_effect=child), \
                    patch.object(cli, "table", return_value=""), contextlib.redirect_stdout(io.StringIO()):
                cli.main("check")
            self.assertEqual(len(calls), 2)
            for cmd in calls:
                self.assertEqual(cmd[cmd.index("--controller") + 1], "default-pose")
                self.assertNotIn("--checkpoint", cmd)

    def test_sanity_table_reports_landing_instead_of_only_takeoff(self):
        result = dict(controller="default-pose", height_m=0., crouch_stretch=1., success_rate=1.,
            landing_distance_past_edge_m_mean=.3, saturation_fraction=.1, peak_foot_force_n=200.,
            max_tilt_deg=15., policy_saturation_fraction=.02, final_height_m_mean=.32,
            final_tilt_deg_mean=2., final_foot_contacts_mean=4., max_stable_s_mean=2.,
            joint_groups={g: dict(peak_abs_torque_nm=20., peak_effort_limit_ratio=.8)
                          for g in ("hip", "thigh", "calf")})
        table = cli.table([result], "check")
        self.assertIn("success[%]", table)
        self.assertIn("final_z[m]", table)
        self.assertIn("stable[s]", table)


if __name__ == "__main__":
    unittest.main()
