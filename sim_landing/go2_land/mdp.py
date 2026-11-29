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
        if getattr(self._env, "hold_replay_pose", False):
            torque = 60.0 * (self._env.handover_pose - q) - 3.0 * dq
            if self._env.debug_dump is not None:
                self._env.debug_dump.begin_tick("hold", self._env.handover_pose,
                    torch.zeros_like(dq), torch.zeros_like(dq), 60.0, 3.0, torque)
        else:
            target = landing_target(
                self._env.handover_pose[:, self._joint_ids], self.processed_actions,
                self._env.episode_length_buf * self._env.step_dt, cfg.handover_blend_s,
                self._asset.data.soft_joint_pos_limits[:, self._joint_ids])
            torque = pd_effort(target, q, dq, cfg.policy_kp, cfg.policy_kd)
            if self._env.debug_dump is not None:
                self._env.debug_dump.begin_tick("policy", target,
                    torch.zeros_like(dq), torch.zeros_like(dq), cfg.policy_kp, cfg.policy_kd, torque)
        self._asset.set_joint_effort_target(torque, joint_ids=self._joint_ids)


def time_since_handover(env):
    return (env.episode_length_buf.float() * env.step_dt / env.cfg.episode_length_s).clamp(0, 1)[:, None]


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
    ground = (s.landed & ~s.box_landing & ~s.failed).float()
    upright, standing = posture_quality(s.tilt, r.data.root_pos_w[:, 2], env.cfg.stand_height)
    if term == "upright":
        return upright
    if term == "height":
        return ground * standing
    if term == "linear":
        return ground * standing * torch.exp(-r.data.root_lin_vel_w.square().sum(-1) / 0.09)
    if term == "angular":
        return ground * standing * torch.exp(-r.data.root_ang_vel_w.square().sum(-1) / 0.25)
    if term == "feet":
        # A partial foothold gives a gradient toward four-foot support.
        return ground * standing * s.contacts().float().mean(-1)
    if term == "torque":
        return s.step_torque_sq
    if term == "impact":
        return (s.step_force - env.cfg.impact_threshold).clamp_min(0).square().sum(-1)
    if term == "near_limit":
        return s.step_near_limit
    if term == "failure":
        return s.failed.float()
    raise ValueError(term)
