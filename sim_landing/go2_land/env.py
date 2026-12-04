"""Replay simulation and cached, asynchronous landing-only episode resets."""
import math
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from .replay import Replay, sdk_to_asset, spawn_distance, warp_time, EDGE_X
from .state import LandingState
from .control import perturb_takeoff, sample_replay_torch


class Go2LandEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.replay = Replay(cfg.trajectory_path)
        r = self.scene["robot"]
        self.order = sdk_to_asset(r.joint_names)
        self.replay_times = torch.as_tensor(self.replay.t, dtype=torch.float32, device=self.device)
        self.replay_values = torch.as_tensor(
            np.stack((self.replay.q[:, self.order], self.replay.dq[:, self.order],
                      self.replay.tau[:, self.order]), axis=1), dtype=torch.float32, device=self.device)
        self.replay_tau_stand = torch.as_tensor(self.replay.tau_stand[self.order], dtype=torch.float32, device=self.device)
        self.replay_tau_hold = torch.as_tensor(self.replay.tau_hold[self.order], dtype=torch.float32, device=self.device)
        print(f"[LAND] SDK -> asset verified: {dict(zip(r.joint_names, self.order.tolist()))}", flush=True)
        print(f"[LAND] crouch={self.replay.tc:.4f}s, detected thrust={self.replay.thrust_time:.4f}s recording time", flush=True)
        print(f"[LAND] landing PD={cfg.policy_kp}/{cfg.policy_kd}, blend={cfg.handover_blend_s}s; "
              f"episode={cfg.episode_length_s}s; actor/critic=44/52", flush=True)
        self.land = LandingState(self)
        self.handover_pose = torch.zeros_like(r.data.joint_pos)
        self.hold_replay_pose = False
        self.replay_frame_callback = None  # evaluation streams frames, including reset replay
        self.debug_dump = None
        self.cache = None
        self.all_ids = torch.arange(self.num_envs, device=self.device)
        self.distance = None
        if cfg.cache_batches < 1 or cfg.crouch_stretch < 1 or not 1 <= cfg.stretch_range[0] <= cfg.stretch_range[1]:
            raise ValueError("Invalid cache batch count or crouch stretch configuration")
        for name in ("takeoff_dvx_range", "takeoff_dvy_range", "takeoff_dvz_range",
                     "takeoff_roll_rate_range", "takeoff_pitch_rate_range", "takeoff_yaw_rate_range",
                     "takeoff_pitch_offset_range", "handover_delay_range"):
            low, high = getattr(cfg, name)
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError(f"Invalid {name}")
        if cfg.handover_delay_range[0] < 0:
            raise ValueError("handover_delay_range must be nonnegative")
        from .env_cfg import ACTOR_OBS_DIM, CRITIC_OBS_DIM
        for name, dim in (("policy", ACTOR_OBS_DIM), ("critic", CRITIC_OBS_DIM)):
            if self.observation_manager.group_obs_dim[name] != (dim,):
                raise ValueError(f"{name} observation mismatch: {self.observation_manager.group_obs_dim[name]}")

    def _set_rows(self, rows):
        terrain = self.scene.terrain
        terrain.terrain_levels[:] = rows
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]

    def _write_state(self, root, q, dq, ids):
        r = self.scene["robot"]
        r.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        r.write_root_velocity_to_sim(root[:, 7:], env_ids=ids)
        r.write_joint_state_to_sim(q, dq, env_ids=ids)

    def _initial_stance(self):
        r = self.scene["robot"]
        root = r.data.default_root_state.clone()
        root[:, :3] += self.scene.env_origins
        root[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=self.device)
        root[:, 7:] = 0
        q = torch.as_tensor(self.replay.q[0, self.order], dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        # Measure extents against the actual USD articulation, including the
        # final recorded pose used for the conservative rear-landing footprint.
        if self.distance is None:
            q_end = torch.as_tensor(self.replay.q[-1, self.order], dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
            self._write_state(root, q_end, torch.zeros_like(q), self.all_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            self.scene.update(self.physics_dt)
            feet = r.data.body_pos_w[:, self.land.foot_ids, 0] - root[:, None, 0]
            rear = max(float((-feet).max()), 0.0)
            self._write_state(root, q, torch.zeros_like(q), self.all_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            self.scene.update(self.physics_dt)
            feet = r.data.body_pos_w[:, self.land.foot_ids, 0] - root[:, None, 0]
            front = max(float(feet.max()), 0.0)
            self.distance = spawn_distance(self.cfg.recorded_travel, front, rear, jitter=self.cfg.spawn_jitter)
            print(f"[LAND] measured front={front:.3f} rear={rear:.3f}; base-edge distance={self.distance:.3f} +/-{self.cfg.spawn_jitter:.3f}m", flush=True)
        root[:, 0] += EDGE_X - self.distance
        root[:, 0] += (torch.rand(self.num_envs, device=self.device) * 2 - 1) * self.cfg.spawn_jitter
        self._write_state(root, q, torch.zeros_like(q), self.all_ids)
        self.scene.reset(self.all_ids)
        self.sim.forward()
        self.scene.update(self.physics_dt)
        return q

    def simulate_replay(self):
        """All envs together, used only before learning or for one-shot eval.

        Save each env at true all-feet lift-off (or failed-takeoff cap). Runtime
        restores perturb that state and continue replay for the sampled delay.
        Waiting for other stretch samples never advances a cached state.
        """
        r, cfg, s = self.scene["robot"], self.cfg, self.land
        q_stand = self._initial_stance()
        if self.debug_dump is not None:
            self.debug_dump.capture_spawn()
        s.reset(self.all_ids)
        stretches = (np.random.uniform(*cfg.stretch_range, self.num_envs) if cfg.randomize_stretch
                     else np.full(self.num_envs, cfg.crouch_stretch))
        s.stretch[:] = torch.as_tensor(stretches, device=self.device)
        thrust = cfg.settle_s + self.replay.thrust_elapsed(stretches)
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        supported = torch.zeros_like(done)
        saved = {"root": torch.zeros_like(r.data.root_state_w), "q": torch.zeros_like(r.data.joint_pos),
                 "dq": torch.zeros_like(r.data.joint_vel), "pose": torch.zeros_like(r.data.joint_pos)}
        metric_names = ("peak_torque", "peak_force", "max_tilt", "sat_steps", "physics_steps")
        for name in metric_names:
            saved[name] = torch.zeros_like(getattr(s, name))
        total = math.ceil(float(np.max(thrust) + cfg.thrust_cap_s) / self.physics_dt)
        for tick in range(total):
            now = tick * self.physics_dt
            if now < cfg.settle_s:
                q, dq = q_stand, torch.zeros_like(q_stand)
                ff = torch.zeros_like(q)
                kd = 5.0
            else:
                qn, dqn, ffn = self.replay.sample(np.full(self.num_envs, now - cfg.settle_s), stretches)
                q, dq, ff = [torch.as_tensor(a[:, self.order], dtype=torch.float32, device=self.device) for a in (qn, dqn, ffn)]
                kd = 3.0
            tau = 60.0 * (q - r.data.joint_pos) + kd * (dq - r.data.joint_vel) + ff
            # Already-handed envs continue with the check script's pose hold;
            # their captured states and metrics below remain fixed.
            hold = 60.0 * (saved["pose"] - r.data.joint_pos) - 3.0 * r.data.joint_vel
            effort = torch.where(done[:, None], hold, tau)
            if self.debug_dump is not None:
                holding = bool(done[0])
                phase = "hold" if holding else ("settle" if now < cfg.settle_s else "replay")
                tr = (float(warp_time(now - cfg.settle_s, stretches[0], self.replay.tc)[0])
                      if phase == "replay" else float("nan"))
                self.debug_dump.begin_tick(phase,
                    saved["pose"] if holding else q, torch.zeros_like(dq) if holding else dq,
                    torch.zeros_like(ff) if holding else ff, 60.0, 3.0 if holding else kd, effort, tr)
            r.set_joint_effort_target(effort)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self._sim_step_counter += 1
            s.sample_physics()
            if self.debug_dump is not None:
                self.debug_dump.end_tick()
            self.scene.update(self.physics_dt)
            t = (tick + 1) * self.physics_dt
            supported |= s.contacts().all(-1)
            after_thrust = torch.as_tensor(t >= thrust, device=self.device)
            cap = torch.as_tensor(t >= thrust + cfg.thrust_cap_s - 1e-9, device=self.device)
            airborne = supported & ~s.contacts().any(-1)
            new = ~done & after_thrust & (airborne | cap)
            if new.any():
                saved["root"][new] = r.data.root_state_w[new]
                saved["q"][new] = r.data.joint_pos[new]
                saved["dq"][new] = r.data.joint_vel[new]
                saved["pose"][new] = q[new]
                s.handover_time[new] = t
                s.handover_velocity[new] = r.data.root_lin_vel_w[new]
                s.cap[new] = cap[new] & ~airborne[new]
                for name in metric_names:
                    saved[name][new] = getattr(s, name)[new]
                done |= new
            if (self.replay_frame_callback is not None and (not done[0] or new[0])
                    and tick % cfg.decimation == cfg.decimation - 1):
                self.replay_frame_callback()
            if done.all():
                break
        if not done.all():
            raise RuntimeError("Replay cap failed to hand over all environments")
        # Replay metrics were frozen at each environment's true lift-off/cap.
        saved["root"][:, :3] -= self.scene.env_origins
        for key in ("handover_time", "handover_velocity", "cap", "stretch"):
            saved[key] = getattr(s, key).clone()
        saved["height"] = self.scene.env_origins[:, 2].clone()
        return saved

    def _build_cache(self):
        self.cache = {}
        original = self.scene.terrain.terrain_levels.clone()
        rows = [0] if self.cfg.pinned_height is not None else range(11)
        for row in rows:
            batches = []
            self._set_rows(row)
            for _ in range(self.cfg.cache_batches):
                batches.append(self.simulate_replay())
            self.cache[row] = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
            capped = self.cache[row]["cap"].float().mean().item()
            print(f"[LAND] cached row {row}: {len(self.cache[row]['q'])} simulated states; capped={capped:.1%}", flush=True)
        self._set_rows(original)

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not hasattr(self, "land"):
            return super()._reset_idx(ids)
        s = self.land
        completed = ids[(self.episode_length_buf[ids] > 0) & ~s.finished[ids]]
        if hasattr(self, "reset_buf"):
            completed = completed[self.reset_buf[completed]]
        else:
            completed = completed[:0]
        if len(completed):
            s.snapshot(completed)
            landing_log = {
                "Landing/landed_fraction": s.last_episode["landed"][completed].float().mean(),
                **{f"Landing/{name}": s.last_episode[name][completed].float().mean()
                   for name in ("four_feet_fraction", "max_stable_s", "final_height_m", "final_lin_speed",
                                "final_ang_speed", "policy_saturated_fraction", "rear_air_s",
                                "peak_front_calf_ratio", "peak_rear_calf_ratio", "handover_delay_s")},
                "Landing/max_nose_down_deg": s.last_episode["max_nose_down_rad"][completed].mean() * 180 / math.pi,
                "Landing/flight_s": s.last_episode["flight_s"][completed][s.last_episode["landed"][completed]].mean()
                    if s.last_episode["landed"][completed].any() else torch.zeros((), device=self.device),
                "Landing/final_tilt_deg": s.last_episode["final_tilt_rad"][completed].mean() * 180 / math.pi,
            }
            episode_success = (s.stable_achieved[completed] & ~s.failed[completed]).float().mean()
            capped_fraction = s.cap[completed].float().mean()
            s.finished[completed] = True
            if not self.cfg.auto_reset:
                return
            if self.cfg.curriculum_enabled:
                success = s.stable_achieved[completed] & ~s.failed[completed]
                terrain = self.scene.terrain
                terrain.update_env_origins(completed,
                    success & (terrain.terrain_levels[completed] < 10), ~success)
        if not self.cfg.auto_reset and len(ids) and s.finished[ids].all():
            return
        if self.cfg.use_cache and self.cache is None:
            self._build_cache()
        super()._reset_idx(ids)
        s.reset(ids)
        if self.cfg.use_cache:
            rows = self.scene.terrain.terrain_levels[ids]
            for row in rows.unique().tolist():
                selected = ids[rows == row]
                bank = self.cache[0 if self.cfg.pinned_height is not None else row]
                pick = torch.randint(len(bank["q"]), (len(selected),), device=self.device)
                self._restore(bank, pick, selected)
        else:
            if len(ids) != self.num_envs:
                raise RuntimeError("Direct replay reset requires all envs; use cache for asynchronous training")
            bank = self.simulate_replay()
            self._restore(bank, self.all_ids, self.all_ids)
        # Clear sensor history/actions at lift-off; replay delay is in the episode.
        self.scene.reset(ids)
        self.action_manager.reset(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(self.physics_dt)
        self.extras["log"]["Curriculum/terrain_row"] = self.scene.terrain.terrain_levels.float().mean()
        if len(completed):
            self.extras["log"].update(landing_log)
            self.extras["log"]["Episode/success"] = episode_success
            self.extras["log"]["Replay/capped_fraction"] = capped_fraction

    def _restore(self, bank, pick, ids):
        s = self.land
        root = bank["root"][pick].clone()
        root[:, :3] += self.scene.env_origins[ids]
        root = perturb_takeoff(root, self.cfg)
        self._write_state(root, bank["q"][pick], bank["dq"][pick], ids)
        self.handover_pose[ids] = bank["pose"][pick]
        s.reset(ids)
        for key in ("handover_time", "handover_velocity", "cap", "stretch"):
            getattr(s, key)[ids] = bank[key][pick]
        s.liftoff_time[ids] = bank["handover_time"][pick]
        low, high = self.cfg.handover_delay_range
        delay = torch.empty(len(ids), device=self.device).uniform_(low, high)
        s.handover_delay_s[ids] = torch.round(delay / self.physics_dt) * self.physics_dt
        s.handover_time[ids] = s.liftoff_time[ids] + s.handover_delay_s[ids]
        s.switched[ids] = s.handover_delay_s[ids] == 0
        s.handover_velocity[ids] = root[:, 7:10]
        if not self.cfg.use_cache:
            # Evaluation reports loads over the whole directly simulated episode.
            # Training starts new reward/load accumulation at lift-off.
            for key in ("peak_torque", "peak_force", "max_tilt", "sat_steps", "physics_steps"):
                getattr(s, key)[ids] = bank[key][pick]
        s.track[ids] = ~bank["cap"][pick]
        s.failed[ids] = bank["cap"][pick]  # capped grounded replay is an explicit failed takeoff

    def delayed_replay(self):
        """Physics-tick switch bookkeeping and device-side recorded targets.

        Returns the mask and recorded q/dq/ff while any episode is delayed.
        The final replay target is latched as the blend's handover pose.
        """
        s = self.land
        waiting = s.air_clock + 1e-6 < s.handover_delay_s
        switch = ~s.switched & ~waiting
        s.handover_velocity[switch] = self.scene["robot"].data.root_lin_vel_w[switch]
        s.switched |= switch
        if not waiting.any():
            return None
        q, dq, ff = sample_replay_torch(
            s.liftoff_time - self.cfg.settle_s + s.air_clock, s.stretch,
            self.replay.tc, self.replay_times, self.replay_values,
            self.replay_tau_stand, self.replay_tau_hold)
        self.handover_pose[waiting] = q[waiting]
        return waiting, q, dq, ff
