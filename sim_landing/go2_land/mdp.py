"""Landing observations, explicit effort action, and additive reward terms."""
import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from .control import landing_target, pd_effort, posture_quality


class LandingAction(JointPositionAction):
    def apply_actions(self):
        # Both phases use zero-gain IdealPDActuator; effort clipping stays there.
        q = self._asset.data.joint_pos[:, self._joint_ids]
        dq = self._asset.data.joint_vel[:, self._joint_ids]
        cfg = self._env.cfg
        replay = self._env.delayed_replay()
        age = self._env.land.policy_age()
        if getattr(self._env, "hold_replay_pose", False):
            target = self._env.handover_pose[:, self._joint_ids]
            kp, kd, phase = 60.0, 3.0, "hold"
        else:
            target = landing_target(
                self._env.handover_pose[:, self._joint_ids], self.processed_actions,
                age, cfg.handover_blend_s,
                self._asset.data.soft_joint_pos_limits[:, self._joint_ids])
            kp, kd, phase = cfg.policy_kp, cfg.policy_kd, "policy"
        torque = pd_effort(target, q, dq, kp, kd)
        if replay is not None:
            waiting, rq, rdq, ff = replay
            replay_torque = (60.0 * (rq[:, self._joint_ids] - q)
                             + 3.0 * (rdq[:, self._joint_ids] - dq) + ff[:, self._joint_ids])
            torque = torch.where(waiting[:, None], replay_torque, torque)
        if self._env.debug_dump is not None:
            if replay is not None and waiting[0]:
                self._env.debug_dump.begin_tick("replay", rq, rdq, ff, 60.0, 3.0, torque)
            else:
                self._env.debug_dump.begin_tick(phase, target,
                    torch.zeros_like(dq), torch.zeros_like(dq), kp, kd, torque)
        self._asset.set_joint_effort_target(torque, joint_ids=self._joint_ids)


def time_since_handover(env):
    # Manager construction probes observations before LandingState exists.
    if not hasattr(env, "land"):
        return torch.zeros((env.num_envs, 1), device=env.device)
    # Fixed 4 s scale (= the original episode, and what the real-robot node feeds),
    # independent of episode_length_s.
    return (env.land.policy_age() / 4.0).clamp(0, 1)[:, None]


def box_height(env):
    return env.scene.env_origins[:, 2:3]


def lower_height(env):
    return env.scene["robot"].data.root_pos_w[:, 2:3]  # generator lower plane is world z=0


def contacts(env):
    if not hasattr(env, "land"):
        return torch.zeros((env.num_envs, 4), device=env.device)
    return env.land.contacts().float()


def failure(env):
    env.land.update()  # termination is evaluated once before reward computation
    return env.land.failed


def reward(env, term):
    s, r = env.land, env.scene["robot"]
    # Every posture term is active for the whole policy phase (switch -> episode end),
    # in flight as well as after touchdown; nothing waits for landing.
    policy = (s.track & s.switched & ~s.failed).float()
    upright, standing = posture_quality(s.tilt, r.data.root_pos_w[:, 2], env.cfg.stand_height)
    if term == "upright":
        return policy * upright
    if term == "height":
        return policy * standing
    if term == "linear":
        return policy * standing * torch.exp(-r.data.root_lin_vel_w.square().sum(-1) / 0.09)
    if term == "angular":
        # Not multiplied by `standing`: body rotation is discouraged even while tilted.
        return policy * torch.exp(-r.data.root_ang_vel_w.square().sum(-1) / 0.25)
    if term == "feet":
        # A partial foothold gives a gradient toward four-foot support.
        return policy * standing * s.contacts().float().mean(-1)
    if term == "torque":
        return s.step_torque_sq
    if term == "knee_overload":
        return s.step_knee_overload
    if term == "pitch_down":
        return s.step_pitch_down
    if term == "roll_rate":
        return policy * r.data.root_ang_vel_b[:, 0].square()
    if term == "yaw_rate":
        return policy * r.data.root_ang_vel_b[:, 2].square()
    if term == "level":
        # Unbounded: grows with roll^2 + pitch^2 away from 0 (upright saturates at large tilt).
        g = r.data.projected_gravity_b
        roll = torch.atan2(g[:, 1], -g[:, 2])
        pitch = torch.asin((-g[:, 0]).clamp(-1, 1))
        return (s.track & s.switched).float() * (roll.square() + pitch.square())
    if term == "rear_air":
        return s.step_rear_air
    if term == "impact":
        return (s.step_force - env.cfg.impact_threshold).clamp_min(0).square().sum(-1)
    if term == "near_limit":
        return s.step_near_limit
    if term == "failure":
        return s.failed.float()
    raise ValueError(term)
