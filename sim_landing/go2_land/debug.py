"""Single-case physics-tick trace. No Isaac imports; NPZ contains no pickles.

q/dq and base_* are direct PhysX state at time=t; q_control/dq_control
are the cached articulation state used to compute the command.
*_after and foot_forces_w are sampled after that tick, at time_end.
applied_torque is the actuator output sent to PhysX, not measured net joint
torque: contacts, velocity constraints and passive joint forces are separate.
"""
import json
import os
from pathlib import Path

import numpy as np


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


class ReplayDebugDump:
    def __init__(self, env, path):
        if env.num_envs != 1:
            raise ValueError("Debug dump requires exactly one environment")
        self.env, self.path = env, Path(path).expanduser()
        self.rows, self.pending = [], None
        r = env.scene["robot"]
        self.static = {
            "joint_names": np.asarray(r.joint_names),
            "sdk_indices_for_asset": array(env.order),
            "foot_names": np.asarray(["FR_foot", "FL_foot", "RR_foot", "RL_foot"]),
            "physics_dt": np.asarray(env.physics_dt),
            "env_origin": array(env.scene.env_origins[0]),
            "metadata_json": np.asarray(json.dumps({
                "trajectory": str(env.cfg.trajectory_path), "stretch": env.cfg.crouch_stretch,
                "height": env.cfg.pinned_height, "settle_s": env.cfg.settle_s,
                "quaternion_order": "wxyz", "units": "SI: s, rad, rad/s, Nm, N, m, m/s",
                "state_timing": "q/dq/base at t; *_after/contact forces at time_end",
                "applied_torque": "actuator output sent to PhysX, not measured net torque",
            })),
        }
        # Read actual PhysX properties, not just requested config values.
        view = r.root_physx_view
        for name, getter in (
            ("joint_stiffness", "get_dof_stiffnesses"),
            ("joint_damping", "get_dof_dampings"),
            ("joint_armature", "get_dof_armatures"),
            ("joint_effort_limits", "get_dof_max_forces"),
            ("joint_velocity_limits", "get_dof_max_velocities"),
            ("joint_position_limits", "get_dof_limits"),
        ):
            self.static[name] = array(getattr(view, getter)()[0])
        if hasattr(view, "get_dof_friction_properties"):
            self.static["joint_friction_properties"] = array(view.get_dof_friction_properties()[0])
        else:
            self.static["joint_friction_coefficients"] = array(view.get_dof_friction_coefficients()[0])

    def state(self):
        view = self.env.scene["robot"].root_physx_view
        root = array(view.get_root_transforms()[0])  # PhysX xyzw -> public wxyz
        velocity = array(view.get_root_velocities()[0])
        return {
            "q": array(view.get_dof_positions()[0]),
            "dq": array(view.get_dof_velocities()[0]),
            "base_pos": root[:3], "base_quat": root[[6, 3, 4, 5]],
            "base_lin_vel": velocity[:3], "base_ang_vel": velocity[3:],
            "foot_pos_w": array(view.get_link_transforms()[0, self.env.land.foot_ids, :3]),
        }

    def capture_spawn(self):
        self.static.update({"spawn_" + k: v for k, v in self.state().items()})

    def begin_tick(self, phase, q, dq, ff, kp, kd, effort, recording_time=float("nan")):
        if self.pending is not None:
            raise RuntimeError("Previous debug tick was not completed")
        now = len(self.rows) * self.env.physics_dt
        self.pending = {
            "time": now, "time_end": now + self.env.physics_dt, "phase": phase,
            "recording_time": recording_time,
            "q_target": array(q[0]), "dq_target": array(dq[0]), "ff": array(ff[0]),
            "kp": kp, "kd": kd, "computed_effort": array(effort[0]),
            "q_control": array(self.env.scene["robot"].data.joint_pos[0]),
            "dq_control": array(self.env.scene["robot"].data.joint_vel[0]),
            **self.state(),
        }

    def end_tick(self):
        if self.pending is None:
            raise RuntimeError("No command captured for debug tick")
        r, s = self.env.scene["robot"], self.env.land
        self.pending.update({k + "_after": v for k, v in self.state().items()})
        self.pending.update({
            "computed_torque": array(r.data.computed_torque[0]),
            "applied_torque": array(r.data.applied_torque[0]),
            "foot_forces_w": array(s.foot_forces_w[0]),
            "foot_contact": array(s.contacts()[0]),
            "base_contact_force": array(s.base_force[0]),
        })
        self.rows.append(self.pending)
        self.pending = None

    def save(self, status="complete"):
        payload = dict(self.static, status=np.asarray(status), ticks=np.asarray(len(self.rows)))
        if self.rows:
            payload.update({key: np.stack([row[key] for row in self.rows]) for key in self.rows[0]})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)
        print(f"[LAND] debug dump: {self.path} ({len(self.rows)} physics ticks; {status})", flush=True)
