"""Go2 landing task only; base locomotion and drop configurations stay intact."""
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as base_mdp
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (ObservationGroupCfg, ObservationTermCfg as Obs,
    RewardTermCfg as Rew, TerminationTermCfg as Done, EventTermCfg as Event, SceneEntityCfg)
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from go2_env_cfg import Go2SceneCfg, ActionsCfg
from go2_drop_jump.terrain import DropBoxTerrainCfg
from go2_drop_jump.geometry import validate_height
from go2_ppo_cfg import Go2FlatPPORunnerCfg
from . import mdp
from .replay import DEFAULT_TRAJECTORY, PLATFORM_WIDTH
from .recording import LandRecordersCfg

ACTOR_OBS_DIM = 44
CRITIC_OBS_DIM = 52  # actor + lin vel(3), lower height(1), contacts(4); height already in actor


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        base_ang_vel = Obs(func=base_mdp.base_ang_vel)
        projected_gravity = Obs(func=base_mdp.projected_gravity)
        joint_pos_rel = Obs(func=base_mdp.joint_pos_rel)
        joint_vel_rel = Obs(func=base_mdp.joint_vel_rel)
        last_action = Obs(func=base_mdp.last_action)
        time = Obs(func=mdp.time_since_handover)
        box_height = Obs(func=mdp.box_height)
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class Critic(Policy):
        base_lin_vel = Obs(func=base_mdp.base_lin_vel)
        lower_height = Obs(func=mdp.lower_height)
        contacts = Obs(func=mdp.contacts)

    policy: Policy = Policy()
    critic: Critic = Critic()


@configclass
class Rewards:
    upright = Rew(func=mdp.reward, weight=2.0, params={"term": "upright"})
    height = Rew(func=mdp.reward, weight=3.0, params={"term": "height"})
    linear = Rew(func=mdp.reward, weight=2.0, params={"term": "linear"})
    angular = Rew(func=mdp.reward, weight=1.0, params={"term": "angular"})
    feet = Rew(func=mdp.reward, weight=1.0, params={"term": "feet"})
    torque = Rew(func=mdp.reward, weight=-0.0002, params={"term": "torque"})
    # At calf saturation: .0032 * (.25 * 45.43)^2 == .0002 * 45.43^2.
    knee_overload = Rew(func=mdp.reward, weight=-0.0032, params={"term": "knee_overload"})
    pitch_down = Rew(func=mdp.reward, weight=-10.0, params={"term": "pitch_down"})
    rear_air = Rew(func=mdp.reward, weight=-1.0, params={"term": "rear_air"})
    # 10 deg roll or pitch -> -0.6/s, 30 deg -> -5.5/s (cf. upright max +2/s).
    level = Rew(func=mdp.reward, weight=-20.0, params={"term": "level"})
    # Body-frame rates over the whole policy phase: 1 rad/s -> -1/s each.
    roll_rate = Rew(func=mdp.reward, weight=-1.0, params={"term": "roll_rate"})
    yaw_rate = Rew(func=mdp.reward, weight=-1.0, params={"term": "yaw_rate"})
    impact = Rew(func=mdp.reward, weight=-0.00002, params={"term": "impact"})
    near_limit = Rew(func=mdp.reward, weight=-0.5, params={"term": "near_limit"})
    joint_limits = Rew(func=base_mdp.joint_pos_limits, weight=-2.0)
    action_rate = Rew(func=base_mdp.action_rate_l2, weight=-0.01)
    # RewardManager multiplies weights by dt; -1000 * .02 = -20 per failure.
    failure = Rew(func=mdp.reward, weight=-1000.0, params={"term": "failure"})


@configclass
class Terminations:
    failure = Done(func=mdp.failure)
    time_out = Done(func=base_mdp.time_out, time_out=True)


@configclass
class Events:
    friction = Event(func=base_mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "static_friction_range": (0.7, 1.1), "dynamic_friction_range": (0.6, 1.0),
        "restitution_range": (0.0, 0.0), "num_buckets": 32, "make_consistent": True})
    mass = Event(func=base_mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "mass_distribution_params": (0.95, 1.05), "operation": "scale", "recompute_inertia": True})


@configclass
class Go2LandEnvCfg(ManagerBasedRLEnvCfg):
    scene: Go2SceneCfg = Go2SceneCfg(num_envs=4096, env_spacing=3.0)
    observations: Observations = Observations()
    actions: ActionsCfg = ActionsCfg()
    rewards: Rewards = Rewards()
    terminations: Terminations = Terminations()
    events: Events = Events()
    recorders: LandRecordersCfg = LandRecordersCfg()
    trajectory_path: str = DEFAULT_TRAJECTORY
    crouch_stretch: float = 3.0
    randomize_stretch: bool = True
    stretch_range: tuple = (1.0, 5.0)
    settle_s: float = 0.3
    thrust_cap_s: float = 0.35
    contact_threshold: float = 5.0
    impact_threshold: float = 150.0
    stand_height: float = 0.32
    success_height_tolerance: float = 0.06
    policy_kp: float = 60.0
    policy_kd: float = 3.0
    handover_blend_s: float = 0.10
    recorded_travel: float = 0.5
    spawn_jitter: float = 0.03
    # Heading-aligned forward/lateral, world vertical; added at true lift-off.
    takeoff_dvx_range: tuple = (-0.2, 0.5)
    takeoff_dvy_range: tuple = (-0.15, 0.15)
    takeoff_dvz_range: tuple = (0.0, 1.0)
    takeoff_roll_rate_range: tuple = (-0.5, 0.5)
    takeoff_pitch_rate_range: tuple = (-1.5, 1.5)
    takeoff_yaw_rate_range: tuple = (-0.3, 0.3)
    takeoff_pitch_offset_range: tuple = (-0.08, 0.08)
    handover_delay_range: tuple = (0.0, 0.05)  # seconds, rounded to nearest physics tick
    use_cache: bool = True
    cache_batches: int = 1  # N simulated samples per height per batch
    curriculum_enabled: bool = True
    pinned_height: float | None = None
    auto_reset: bool = True

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = 4
        # Even ~0.65 s flight (vz~2.2 m/s, 0.5 m drop) leaves >3 s;
        # enough for recovery plus the unchanged 1 s stable hold.
        self.episode_length_s = 10.0  # was 4.0; longer hold so the policy learns to stay still (obs clock still saturates at 4 s)
        self.is_finite_horizon = True
        self.scene.contact_forces.update_period = self.sim.dt
        self.actions.joint_pos.class_type = mdp.LandingAction
        # Exact explicit control law, hard URDF effort/speed caps. No hidden PD
        # or undocumented torque-speed envelope on top of the replay command.
        self.scene.robot.actuators = {
            group: IdealPDActuatorCfg(joint_names_expr=[f".*_{group}_joint"],
                effort_limit=effort, effort_limit_sim=effort, velocity_limit=velocity,
                velocity_limit_sim=velocity, stiffness=0.0, damping=0.0,
                friction=0.0,  # preserve UNITREE_GO2_CFG; do not inherit USD friction
                # Reflected rotor inertia. With the USD's zero armature, a kp=60
                # explicit PD at 200 Hz oscillates on the light leg links (debug
                # dump: joint speed pinned at its cap while merely standing).
                # 0.01 matches MuJoCo Menagerie's Go2, where the same replay works.
                armature=0.01)
            # Calf speed: the URDF lists 15.70 rad/s, but the real robot reached
            # 20.6 rad/s in the recorded FrontJump, so the URDF value is not a
            # hard limit; capping at it brakes the replayed thrust.
            for group, effort, velocity in (("hip", 23.7, 30.1), ("thigh", 23.7, 30.1), ("calf", 45.43, 25.0))}
        self.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="generator",
            collision_group=-1, max_init_terrain_level=0,
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                friction_combine_mode="multiply", restitution_combine_mode="multiply"),
            terrain_generator=TerrainGeneratorCfg(size=(6.0, 6.0), border_width=2.0,
                num_rows=11, num_cols=1, curriculum=True, difficulty_range=(0.0, 1.0), use_cache=False,
                sub_terrains={"box": DropBoxTerrainCfg(proportion=1.0,
                    platform_width=PLATFORM_WIDTH, box_height_range=(0.0, 0.5), double_box=False)}))
        self.sim.physics_material = self.scene.terrain.physics_material
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.eye = (3.0, 3.0, 1.8)
        self.viewer.lookat = (1.0, 0.0, 0.3)
        if self.pinned_height is not None:
            pin_land_height(self, self.pinned_height)


@configclass
class Go2LandEnvCfg_PLAY(Go2LandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.randomize_stretch = False
        self.curriculum_enabled = False


def pin_land_height(cfg, height):
    cfg.pinned_height = validate_height(height)
    cfg.scene.terrain.terrain_generator.sub_terrains["box"].pinned_height = cfg.pinned_height
    cfg.curriculum_enabled = False


@configclass
class Go2LandPPORunnerCfg(Go2FlatPPORunnerCfg):
    experiment_name = "go2_land"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    def __post_init__(self):
        # The old entropy bonus grew std to 18 while wrapper actions clipped at
        # +/-5. Reward physical recovery, not entropy outside the actuator range.
        self.policy.init_noise_std = 0.35
        self.policy.actor_obs_normalization = True
        self.policy.critic_obs_normalization = True
        self.algorithm.entropy_coef = 0.0
