"""Train the Go2 flat-terrain velocity policy with rsl_rl PPO.

Self-contained: no gym registration, no hydra. The env config lives in
go2_env_cfg.py and the PPO config is declared below.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train a Unitree Go2 locomotion policy.")
parser.add_argument("--task", type=str, default="flat", choices=["flat", "slope", "slope_plane", "speed", "jump", "paper_jump", "drop", "land", "beam", "gait", "parkour", "bound", "reggae"], help="Which environment to train.")
parser.add_argument("--land_trajectory", default=None, help="Read-only landing replay NPZ path (task land).")
parser.add_argument("--land_cache_batches", type=int, default=1, help="Simulated replay populations per height (task land).")
parser.add_argument("--land_recorded_travel", type=float, default=0.5, help="Flat-ground replay displacement for land spawn geometry [m].")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel envs.")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO iterations.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run_name", type=str, default="", help="Suffix for the log directory.")
parser.add_argument("--resume", type=str, default=None, help="Checkpoint .pt to resume from.")
parser.add_argument("--log_root", type=str, default="/go2_loco/logs", help="Where runs are written.")
parser.add_argument(
    "--hip-weight", type=float, default=None, dest="hip_weight",
    help="Override the hip-deviation penalty weight for the bound task.",
)
parser.add_argument(
    "--initial-speed-level",
    type=int,
    default=None,
    dest="initial_speed_level",
    help="Start the speed curriculum at this level instead of 0. Curriculum state "
         "lives in the environment, not the checkpoint, so a resumed run would "
         "otherwise re-climb all the way from walking pace.",
)
parser.add_argument(
    "--deploy_obs",
    action="store_true",
    help="Drop base_lin_vel from the observation (48 -> 45). The real Go2's "
         "LowState carries no body velocity, so a policy that expects it is fed "
         "zeros on hardware -- a distribution shift it never saw in training.",
)
parser.add_argument("--physx_lite", action="store_true", help="Shrink PhysX GPU buffers to share a busy GPU.")
parser.add_argument("--learning_rate", type=float, default=None, help="Override the PPO learning rate.")
parser.add_argument("--height_target", type=float, default=None, help="Override base_height_l2 target [m].")
parser.add_argument("--height_weight", type=float, default=None, help="Override base_height_l2 weight.")
parser.add_argument("--smoke", action="store_true", help="4 envs, 2 iterations (land: 12, to cross a full landing episode).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.smoke:
    args_cli.num_envs = 4
    args_cli.max_iterations = 12 if args_cli.task == "land" else 2
    args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest follows."""

import importlib.metadata as metadata
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from go2_ppo_cfg import Go2FlatPPORunnerCfg


class PositiveRewardWrapper(gym.Wrapper):
    """Clip the summed per-step reward at zero.

    Extreme Parkour sets `only_positive_rewards = True`, and legged_robot.py
    applies it as `rew_buf = clip(rew_buf, min=0)` after summing every term and
    before adding any termination bonus. Its config comments the reason: a
    negative total makes ending the episode early the profitable move. Isaac
    Lab's RewardManager has no equivalent, so it is applied here.
    """

    def step(self, action):
        obs, rew, terminated, truncated, info = self.env.step(action)
        return obs, torch.clamp(rew, min=0.0), terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    if args_cli.task == "land":
        from go2_land.env_cfg import Go2LandEnvCfg

        env_cfg = Go2LandEnvCfg()
        if args_cli.land_trajectory:
            env_cfg.trajectory_path = args_cli.land_trajectory
        env_cfg.cache_batches = args_cli.land_cache_batches
        env_cfg.recorded_travel = args_cli.land_recorded_travel
    elif args_cli.task == "drop":
        from go2_drop_jump.env_cfg import Go2DropJumpEnvCfg

        env_cfg = Go2DropJumpEnvCfg()
    elif args_cli.task == "bound":
        from go2_bound_env_cfg import Go2BoundEnvCfg

        env_cfg = Go2BoundEnvCfg()
    elif args_cli.task == "parkour":
        from go2_parkour_env_cfg import Go2ParkourEnvCfg

        env_cfg = Go2ParkourEnvCfg()
    elif args_cli.task == "reggae":
        from go2_reggae_env_cfg import Go2ReggaeEnvCfg

        env_cfg = Go2ReggaeEnvCfg()
    elif args_cli.task == "gait":
        from go2_gait_env_cfg import Go2GaitEnvCfg

        env_cfg = Go2GaitEnvCfg()
    elif args_cli.task == "beam":
        from go2_beam_env_cfg import Go2BeamEnv, Go2BeamEnvCfg

        env_cfg = Go2BeamEnvCfg()
    elif args_cli.task == "paper_jump":
        from go2_paper_jump_env_cfg import Go2JumpEnv, Go2PaperJumpEnvCfg

        env_cfg = Go2PaperJumpEnvCfg()
    elif args_cli.task == "jump":
        from go2_jump_env_cfg import Go2JumpEnvCfg

        env_cfg = Go2JumpEnvCfg()
    elif args_cli.task == "speed":
        from go2_speed_env_cfg import Go2SpeedEnvCfg

        env_cfg = Go2SpeedEnvCfg()
    elif args_cli.task == "slope_plane":
        from go2_slope_plane_env_cfg import Go2SlopePlaneEnvCfg

        env_cfg = Go2SlopePlaneEnvCfg()
    elif args_cli.task == "slope":
        from go2_slope_env_cfg import Go2SlopeEnvCfg

        env_cfg = Go2SlopeEnvCfg()
    else:
        from go2_env_cfg import Go2FlatEnvCfg

        env_cfg = Go2FlatEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.hip_weight is not None:
        # Set it on the built config, not on the module global: the config was
        # already constructed above, so rebinding the global changed nothing and
        # the sweep silently reran the default weight.
        env_cfg.rewards.joint_deviation_hip_l1.weight = args_cli.hip_weight
    if args_cli.initial_speed_level is not None:
        import go2_speed_env_cfg as spd

        spd.INITIAL_SPEED_LEVEL = args_cli.initial_speed_level
    if args_cli.deploy_obs and args_cli.task not in ("drop", "land"):
        env_cfg.observations.policy.base_lin_vel = None
    env_cfg.seed = args_cli.seed
    if args_cli.height_target is not None:
        env_cfg.rewards.base_height_l2.params["target_height"] = args_cli.height_target
    if args_cli.height_weight is not None:
        env_cfg.rewards.base_height_l2.weight = args_cli.height_weight
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    if args_cli.task == "land":
        from go2_land.env_cfg import Go2LandPPORunnerCfg

        agent_cfg = Go2LandPPORunnerCfg()
    elif args_cli.task == "drop":
        from go2_drop_jump.ppo import Go2DropJumpPPORunnerCfg

        agent_cfg = Go2DropJumpPPORunnerCfg()
    else:
        agent_cfg = Go2FlatPPORunnerCfg()
    agent_cfg.experiment_name = f"go2_{args_cli.task}"
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    if args_cli.task == "paper_jump":
        # Walking never needs more than about +-2, so this trainer clips at 5.
        # A jump does: folding the thigh to its limit takes an action of 10.8 and
        # straightening it -9.5, both outside that clip, so the crouch-and-extend
        # was literally not expressible -- three 3000-iteration runs all ended at
        # the do-nothing reward. The paper leaves it effectively unbounded
        # (clip_actions = 100). Verified open-loop: driving the joints to their
        # limits gets the base to 0.63 m.
        agent_cfg.clip_actions = 100.0
    if args_cli.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args_cli.learning_rate
    if args_cli.physx_lite or args_cli.smoke:
        # the workstation GPU is shared; mGpuContactPairsDev alone is 80 bytes x
        # gpu_max_rigid_contact_count, i.e. 671 MB at the 2**23 default
        env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**21
        env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**14
        env_cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**18
        env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**18
        env_cfg.sim.physx.gpu_collision_stack_size = 2**23
    if args_cli.smoke:
        agent_cfg.save_interval = 1
    # rsl-rl >= 3.0 renamed several fields; this backfills obs_groups etc.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    log_root = os.path.abspath(os.path.join(args_cli.log_root, agent_cfg.experiment_name))
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args_cli.run_name:
        run_dir += f"_{args_cli.run_name}"
    log_dir = os.path.join(log_root, run_dir)
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] logging to: {log_dir}", flush=True)

    env_cfg.log_dir = log_dir
    if args_cli.task == "land":
        from go2_land.env import Go2LandEnv

        env = Go2LandEnv(cfg=env_cfg)
    elif args_cli.task == "drop":
        from go2_drop_jump.env import Go2DropJumpEnv

        env = Go2DropJumpEnv(cfg=env_cfg)
    elif args_cli.task == "beam":
        # this task needs the band geometry, which the env subclass owns
        from go2_beam_env_cfg import Go2BeamEnv

        env = Go2BeamEnv(cfg=env_cfg)
    elif args_cli.task == "paper_jump":
        # this task needs the Ji-2022 reward composition, which lives in a subclass
        from go2_paper_jump_env_cfg import Go2JumpEnv

        env = Go2JumpEnv(cfg=env_cfg)
    else:
        env = ManagerBasedRLEnv(cfg=env_cfg)
    if args_cli.task == "bound":
        from go2_bound_env_cfg import Go2BoundEnvCfg

        env_cfg = Go2BoundEnvCfg()
    elif args_cli.task == "parkour":
        env = PositiveRewardWrapper(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume is not None:
        print(f"[INFO] resuming from: {args_cli.resume}", flush=True)
        # Full runner load retains actor/critic observation normalizers as well
        # as model/optimizer/iteration state (land model_2749.pt is compatible).
        runner.load(args_cli.resume)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    t0 = time.time()
    # Keep drop/land initial-state episodes intact, including handover age.
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=args_cli.task not in ("drop", "land"))
    print(f"[INFO] training time: {round(time.time() - t0, 2)} s", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
