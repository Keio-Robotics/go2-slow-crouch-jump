"""PPO hyper-parameters for the Go2 flat locomotion policy.

Kept in its own module so both train_go2.py and play_go2.py can import it
without pulling in the other's argparse / AppLauncher.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class Go2FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "go2_flat"
    # A safety net: one pathological env should never be able to wreck an update.
    clip_actions = 5.0  # normal actions sit near +/-2; 100 was no bound at all
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        # Parametrise the exploration std in log space. With the default "scalar"
        # form the std is a raw learnable parameter that can be driven negative,
        # which kills the run with "normal expects all elements of std >= 0.0".
        # That failure ended three separate slope runs.
        noise_std_type="log",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
