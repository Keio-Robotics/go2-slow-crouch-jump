"""Landing gates and pre-reset episode snapshots, sampled at 200 Hz."""
import math
import torch
from .replay import EDGE_X


class LandingState:
    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        legs = ("FR", "FL", "RR", "RL")
        self.foot_ids, _ = self.robot.find_bodies([f"{leg}_foot" for leg in legs], preserve_order=True)
        self.sensor_feet, _ = self.sensor.find_bodies([f"{leg}_foot" for leg in legs], preserve_order=True)
        self.base_ids, _ = self.sensor.find_bodies("base")
        if len(self.foot_ids) != 4 or len(self.sensor_feet) != 4 or len(self.base_ids) != 1:
            raise ValueError("Go2 feet/base must resolve by name in articulation AND sensor")
        self.limits = torch.tensor([45.43 if "calf" in n else 23.7 for n in self.robot.joint_names], device=env.device)
        self.front_calves = [i for i, n in enumerate(self.robot.joint_names)
                             if n in ("FR_calf_joint", "FL_calf_joint")]
        self.rear_calves = [i for i, n in enumerate(self.robot.joint_names)
                            if n in ("RR_calf_joint", "RL_calf_joint")]
        self.calves = self.front_calves + self.rear_calves
        if len(self.front_calves) != 2 or len(self.rear_calves) != 2:
            raise ValueError("Go2 front/rear calf joints must resolve by name")
        self.completed = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_episode = {}
        self.buffers = {}
        for name in ("landed", "first_touchdown_lower", "box_landing", "cleared_edge", "failed", "stable_achieved", "track", "finished", "cap", "front_touched", "switched"):
            self.buffers[name] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for name in ("stable_s", "tilt", "peak_force", "max_tilt", "sat_steps", "physics_steps",
                     "flight_s", "air_clock", "landing_distance", "handover_time", "stretch",
                     "step_torque_sq", "step_near_limit", "max_stable_s", "ground_steps", "four_feet_steps",
                     "policy_sat_steps", "policy_physics_steps", "liftoff_time", "handover_delay_s",
                     "step_knee_overload", "step_pitch_down", "step_rear_air", "rear_air_s",
                     "max_nose_down_rad", "peak_front_calf_ratio", "peak_rear_calf_ratio",
                     "knee_overload_integral", "pitch_down_integral"):
            self.buffers[name] = torch.zeros(env.num_envs, device=env.device)
        for name, size in (("peak_torque", 12), ("handover_velocity", 3), ("step_force", 4)):
            self.buffers[name] = torch.zeros((env.num_envs, size), device=env.device)
        for name, value in self.buffers.items():
            setattr(self, name, value)
        self.forces = torch.zeros((env.num_envs, 4), device=env.device)
        self.foot_forces_w = torch.zeros((env.num_envs, 4, 3), device=env.device)
        self.base_force = torch.zeros(env.num_envs, device=env.device)

    def reset(self, ids):
        for value in self.buffers.values():
            value[ids] = 0
        self.landing_distance[ids] = float("nan")
        self.forces[ids] = 0
        self.foot_forces_w[ids] = 0
        self.base_force[ids] = 0

    def contacts(self):
        return self.forces > self.env.cfg.contact_threshold

    def policy_age(self):
        return (self.air_clock - self.handover_delay_s).clamp_min(0)

    def begin_step(self):
        self.step_force.zero_()
        self.step_torque_sq.zero_()
        self.step_near_limit.zero_()
        self.step_knee_overload.zero_()
        self.step_pitch_down.zero_()
        self.step_rear_air.zero_()

    def sample_physics(self):
        env, r = self.env, self.robot
        raw = self.sensor.contact_physx_view.get_net_contact_forces(dt=env.physics_dt)
        raw = raw.reshape(env.num_envs, -1, 3)
        self.foot_forces_w[:] = raw[:, self.sensor_feet]
        self.forces[:] = self.foot_forces_w.norm(dim=-1)
        self.base_force[:] = raw[:, self.base_ids].norm(dim=-1).amax(-1)
        applied = r.data.applied_torque.abs()
        self.peak_torque[:] = torch.maximum(self.peak_torque, applied)
        self.peak_force[:] = torch.maximum(self.peak_force, self.forces.amax(-1))
        self.step_force[:] = torch.maximum(self.step_force, self.forces)
        self.step_torque_sq += applied.square().sum(-1) / env.cfg.decimation
        overload = (applied[:, self.calves] - 0.75 * 45.43).clamp_min(0).square().sum(-1)
        self.step_knee_overload += overload / env.cfg.decimation
        self.knee_overload_integral += overload * self.track * env.physics_dt
        self.step_near_limit += (applied / self.limits - 0.9).clamp_min(0).square().sum(-1) / env.cfg.decimation
        saturated = ~torch.isclose(r.data.computed_torque, r.data.applied_torque, atol=1e-3, rtol=1e-3)
        self.sat_steps += saturated.any(-1)
        self.physics_steps += 1
        policy = self.track & self.switched
        self.policy_sat_steps += policy & saturated.any(-1)
        self.policy_physics_steps += policy
        for ids, peak in ((self.front_calves, self.peak_front_calf_ratio),
                          (self.rear_calves, self.peak_rear_calf_ratio)):
            peak[:] = torch.maximum(peak, applied[:, ids].amax(-1) / 45.43 * self.track)
        root = r.root_physx_view.get_root_transforms()  # xyzw
        self.tilt[:] = torch.acos((1 - 2 * (root[:, 3].square() + root[:, 4].square())).clamp(-1, 1))
        self.max_tilt[:] = torch.maximum(self.max_tilt, self.tilt)
        # Latch transient base/tilt failures at physics rate from true lift-off.
        self.failed |= self.track & ((self.base_force > 1.0) | (self.tilt > math.pi / 3))
        self.air_clock += self.track.float() * env.physics_dt
        touching = self.track & self.contacts().any(-1)
        first = touching & ~self.landed
        if touching.any():
            feet = r.root_physx_view.get_link_transforms()[:, self.foot_ids, :3]
            local = feet - env.scene.env_origins[:, None, :]
            on_box = (local[..., 0].abs() <= EDGE_X + 0.01) & (local[..., 1].abs() <= EDGE_X + 0.01)
            # At h=0 the edge is a spatial boundary, even though both surfaces coincide.
            on_box &= feet[..., 2] >= env.scene.env_origins[:, None, 2] - 0.06
            bad = (on_box & self.contacts()).any(-1)
            self.box_landing |= touching & bad
            self.first_touchdown_lower[first] = ~bad[first]
            clear = (local[..., 0] > EDGE_X).all(-1) & (root[:, 0] > env.scene.env_origins[:, 0] + EDGE_X)
            self.cleared_edge[first] = clear[first] & ~bad[first]
            self.landed[first] = True
            self.flight_s[first] = self.air_clock[first]
            self.landing_distance[first] = root[first, 0] - env.scene.env_origins[first, 0] - EDGE_X
        self.failed |= self.box_landing
        # PhysX quaternion is xyzw. +pitch rotates +X toward -Z: nose-down.
        pitch = torch.asin((2 * (root[:, 6] * root[:, 4] - root[:, 5] * root[:, 3])).clamp(-1, 1))
        after_touch = self.track & self.landed
        self.max_nose_down_rad[:] = torch.maximum(self.max_nose_down_rad, pitch.clamp_min(0) * after_touch)
        pitch_cost = (pitch - math.radians(5)).clamp_min(0).square() * (self.track & self.switched)  # whole policy phase
        self.step_pitch_down += pitch_cost / env.cfg.decimation
        self.pitch_down_integral += pitch_cost * env.physics_dt
        front = self.contacts()[:, :2].any(-1)
        self.front_touched |= self.track & front
        rear_air = self.track & self.front_touched & front & ~self.contacts()[:, 2:].any(-1)
        self.step_rear_air += rear_air.float() / env.cfg.decimation
        self.rear_air_s += rear_air.float() * env.physics_dt

    def update(self):
        env, r = self.env, self.robot
        local = r.data.body_pos_w[:, self.foot_ids] - env.scene.env_origins[:, None, :]
        lower = ((local[..., 0] > EDGE_X + 0.01) & (r.data.body_pos_w[:, self.foot_ids, 2] < 0.08)).all(-1)
        lower &= r.data.root_pos_w[:, 0] > env.scene.env_origins[:, 0] + EDGE_X
        stable = (self.landed & lower & self.contacts().all(-1) & ~self.failed
                  & (self.tilt < math.radians(20))
                  & ((r.data.root_pos_w[:, 2] - env.cfg.stand_height).abs() < env.cfg.success_height_tolerance)
                  & (r.data.root_lin_vel_w.norm(dim=-1) < 0.15)
                  & (r.data.root_ang_vel_w.norm(dim=-1) < 0.5))  # 0.3 was unreachable under PPO action noise (mean 0.31 at a steady stand)
        self.stable_s[:] = torch.where(stable, self.stable_s + env.step_dt, 0.0)
        self.max_stable_s[:] = torch.maximum(self.max_stable_s, self.stable_s)
        self.stable_achieved |= self.stable_s >= 1.0 - 1e-6
        self.ground_steps += self.landed
        self.four_feet_steps += self.landed & self.contacts().all(-1)

    def snapshot(self, ids):
        values = {
            "success": self.stable_achieved & ~self.failed,
            "landed": self.landed, "first_touchdown_lower": self.first_touchdown_lower,
            "box_landing": self.box_landing, "cleared_edge": self.cleared_edge,
            "landing_distance": self.landing_distance, "flight_s": self.flight_s,
            "peak_torque": self.peak_torque, "peak_torque_ratio": self.peak_torque / self.limits,
            "peak_foot_force": self.peak_force, "max_tilt_rad": self.max_tilt,
            "saturated_fraction": self.sat_steps / self.physics_steps.clamp_min(1),
            "policy_saturated_fraction": self.policy_sat_steps / self.policy_physics_steps.clamp_min(1),
            "four_feet_fraction": self.four_feet_steps / self.ground_steps.clamp_min(1),
            "max_stable_s": self.max_stable_s,
            "final_height_m": self.robot.data.root_pos_w[:, 2],
            "final_tilt_rad": self.tilt,
            "final_lin_speed": self.robot.data.root_lin_vel_w.norm(dim=-1),
            "final_ang_speed": self.robot.data.root_ang_vel_w.norm(dim=-1),
            "final_foot_contacts": self.contacts().sum(-1),
            "handover_time": self.handover_time, "handover_velocity": self.handover_velocity,
            "liftoff_time": self.liftoff_time, "handover_delay_s": self.handover_delay_s,
            "max_nose_down_rad": self.max_nose_down_rad, "rear_air_s": self.rear_air_s,
            "peak_front_calf_ratio": self.peak_front_calf_ratio,
            "peak_rear_calf_ratio": self.peak_rear_calf_ratio,
            "knee_overload_integral": self.knee_overload_integral,
            "pitch_down_integral": self.pitch_down_integral,
            "handover_capped": self.cap, "crouch_stretch": self.stretch,
            "terminated": self.failed,
        }
        for name, value in values.items():
            if name not in self.last_episode:
                self.last_episode[name] = torch.zeros_like(value)
            self.last_episode[name][ids] = value[ids]
        self.completed[ids] += 1
