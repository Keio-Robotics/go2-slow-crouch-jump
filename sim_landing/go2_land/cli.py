"""Single-process-per-case diagnostics/evaluation; parent has no Isaac imports."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .replay import DEFAULT_TRAJECTORY

active_debug_dump = None  # retained for partial trace saving on worker failure


def numbers(value):
    try:
        result = [float(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers") from exc
    if not result or any(not math.isfinite(x) for x in result):
        raise argparse.ArgumentTypeError("Expected finite numbers")
    return result


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [finite(x) for x in value]
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    return value


def summarize(base, height, stretch, mode):
    saved = base.land.last_episode
    names = base.scene["robot"].joint_names
    landed = saved["landed"].bool()
    lower = saved["first_touchdown_lower"].bool()
    def mean(key, mask=None):
        v = saved[key] if mask is None else saved[key][mask]
        return v.float().mean().item() if v.numel() else None
    def extrema(key, mask, reduce):
        v = saved[key][mask]
        return getattr(v, reduce)().item() if v.numel() else None
    groups = {}
    for group in ("hip", "thigh", "calf"):
        ids = [i for i, name in enumerate(names) if name.endswith(f"_{group}_joint")]
        groups[group] = {
            "peak_abs_torque_nm": saved["peak_torque"][:, ids].max().item(),
            "peak_effort_limit_ratio": saved["peak_torque_ratio"][:, ids].max().item(),
            "effort_limit_nm": base.land.limits[ids[0]].item(),
        }
    result = {
        "height_m": height, "crouch_stretch": stretch, "num_episodes": base.num_envs,
        "mode": mode, "joint_names": list(names), "joint_groups": groups,
        "success_rate": mean("success"), "first_touchdown_lower_fraction": lower.float().mean().item(),
        "cleared_edge_fraction": mean("cleared_edge"),
        "handover_time_s_mean": mean("handover_time"),
        "handover_vx_m_s_mean": saved["handover_velocity"][:, 0].mean().item(),
        "handover_vz_m_s_mean": saved["handover_velocity"][:, 2].mean().item(),
        "handover_capped_fraction": mean("handover_capped"),
        "flight_time_s_mean": mean("flight_s", landed),
        "flight_time_s_min": extrema("flight_s", landed, "min"),
        "flight_time_s_max": extrema("flight_s", landed, "max"),
        "handover_delay_s_mean": mean("handover_delay_s"),
        "max_nose_down_deg_mean": math.degrees(mean("max_nose_down_rad", landed)) if landed.any() else None,
        "max_nose_down_deg": math.degrees(extrema("max_nose_down_rad", landed, "max")) if landed.any() else None,
        "rear_air_time_s_mean": mean("rear_air_s"),
        "peak_front_calf_ratio_mean": mean("peak_front_calf_ratio"),
        "peak_front_calf_ratio": saved["peak_front_calf_ratio"].max().item(),
        "peak_rear_calf_ratio_mean": mean("peak_rear_calf_ratio"),
        "peak_rear_calf_ratio": saved["peak_rear_calf_ratio"].max().item(),
        "knee_overload_nm2_s_mean": mean("knee_overload_integral"),
        "pitch_down_rad2_s_mean": mean("pitch_down_integral"),
        "landing_distance_past_edge_m_mean": mean("landing_distance", lower),
        "peak_foot_force_n": saved["peak_foot_force"].max().item(),
        "max_tilt_deg": math.degrees(saved["max_tilt_rad"].max().item()),
        "saturation_fraction": mean("saturated_fraction"),
        "policy_saturation_fraction": mean("policy_saturated_fraction"),
        "four_feet_fraction": mean("four_feet_fraction"),
        "max_stable_s_mean": mean("max_stable_s"),
        "final_height_m_mean": mean("final_height_m"),
        "final_tilt_deg_mean": math.degrees(mean("final_tilt_rad")),
        "final_lin_speed_m_s_mean": mean("final_lin_speed"),
        "final_ang_speed_rad_s_mean": mean("final_ang_speed"),
        "final_foot_contacts_mean": mean("final_foot_contacts"),
        "spawn_distance_m": base.distance,
        "per_env": [{"env_id": i, **{name: value[i].tolist() for name, value in saved.items()}}
                    for i in range(base.num_envs)],
    }
    return finite(result)


def table(results, mode):
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"
    if mode == "check" and all(r.get("controller", "replay-hold") == "replay-hold" for r in results):
        lines = ["height stretch handover[s] vx[m/s] vz[m/s] flight[s] lower[%] clear[%] cap[%] calf[Nm]"]
        for r in results:
            lines.append(f"{r['height_m']:.2f} {r['crouch_stretch']:.1f} "
                f"{fmt(r['handover_time_s_mean'])} {fmt(r['handover_vx_m_s_mean'])} "
                f"{fmt(r['handover_vz_m_s_mean'])} {fmt(r['flight_time_s_mean'])} "
                f"{100*r['first_touchdown_lower_fraction']:.1f} {100*r['cleared_edge_fraction']:.1f} "
                f"{100*r['handover_capped_fraction']:.1f} {r['joint_groups']['calf']['peak_abs_torque_nm']:.2f}")
    else:
        lines = ["height stretch success[%] land[m] hip[Nm/limit] thigh[Nm/limit] calf[Nm/limit] sat[%] foot[N] tilt[deg] policy_sat[%] final_z[m] final_tilt[deg] feet stable[s] flight_mean/min/max[s] nose_down_max[deg] rear_air_mean[s] front_calf_peak[limit] rear_calf_peak[limit]"]
        for r in results:
            groups = " ".join(f"{g['peak_abs_torque_nm']:.2f}/{g['peak_effort_limit_ratio']:.3f}"
                              for g in r["joint_groups"].values())
            lines.append(f"{r['height_m']:.2f} {r['crouch_stretch']:.1f} {100*r['success_rate']:.1f} "
                f"{fmt(r['landing_distance_past_edge_m_mean'])} {groups} "
                f"{100*r['saturation_fraction']:.2f} {r['peak_foot_force_n']:.1f} {r['max_tilt_deg']:.1f} "
                f"{100*r['policy_saturation_fraction']:.2f} {r['final_height_m_mean']:.3f} "
                f"{r['final_tilt_deg_mean']:.1f} {r['final_foot_contacts_mean']:.1f} {r['max_stable_s_mean']:.2f} "
                f"{fmt(r.get('flight_time_s_mean'))}/{fmt(r.get('flight_time_s_min'))}/{fmt(r.get('flight_time_s_max'))} "
                f"{fmt(r.get('max_nose_down_deg'))} {fmt(r.get('rear_air_time_s_mean'))} "
                f"{fmt(r.get('peak_front_calf_ratio'))} {fmt(r.get('peak_rear_calf_ratio'))}")
    return "\n".join(lines) + "\n"


def run_worker(args, mode):
    global active_debug_dump
    # Import/start Isaac only here. Every height/stretch gets a fresh process.
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, device=args.device, enable_cameras=args.video)
    app = launcher.app
    import torch
    from .env import Go2LandEnv
    from .env_cfg import Go2LandEnvCfg_PLAY, Go2LandPPORunnerCfg, pin_land_height

    cfg = Go2LandEnvCfg_PLAY()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    cfg.use_cache = False
    cfg.auto_reset = False
    cfg.crouch_stretch = args.crouch_stretch
    cfg.trajectory_path = args.trajectory
    cfg.recorded_travel = args.recorded_travel
    if args.episode_s:
        cfg.episode_length_s = args.episode_s  # longer viewing window; policy obs clock saturates at 4 s anyway
    pin_land_height(cfg, args.height)
    condition = "nominal" if mode == "check" or args.nominal else args.handover_condition
    if mode == "check" or args.nominal:
        cfg.events.friction = None
        cfg.events.mass = None
    if condition in ("nominal", "real-like"):
        for name in ("takeoff_dvx_range", "takeoff_dvy_range", "takeoff_dvz_range",
                     "takeoff_roll_rate_range", "takeoff_pitch_rate_range", "takeoff_yaw_rate_range",
                     "takeoff_pitch_offset_range", "handover_delay_range"):
            setattr(cfg, name, (0.0, 0.0))
        if condition == "real-like":
            cfg.takeoff_dvx_range = (0.1, 0.1)
            cfg.takeoff_dvz_range = (0.9, 0.9)
            cfg.handover_delay_range = (0.035, 0.035)
    base = Go2LandEnv(cfg=cfg, render_mode="rgb_array" if args.video else None)
    if args.debug_dump:
        from .debug import ReplayDebugDump
        active_debug_dump = base.debug_dump = ReplayDebugDump(base, args.debug_dump)
    if mode == "eval":
        import importlib.metadata as metadata
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        agent = Go2LandPPORunnerCfg()
        agent.device = base.device
        agent = handle_deprecated_rsl_rl_cfg(agent, metadata.version("rsl-rl-lib"))
        wrapped = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=base.device)
        runner.load(str(Path(args.checkpoint).expanduser()))
        policy = runner.get_inference_policy(device=base.device)
    else:
        # default-pose sends exactly zero residuals through the training action
        # path, including the new gains, target limits and handover blend.
        base.hold_replay_pose = args.controller == "replay-hold"

    writer = None
    if args.video:
        import imageio.v2 as imageio
        video = Path(args.out).with_suffix(".mp4")
        video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(video), fps=50, codec="libx264")
        def capture():
            # Reset replay steps use render=False, so explicitly update RTX.
            base.sim.render()
            writer.append_data(base.render())
        base.replay_frame_callback = capture
    # Explicit final reset anchors both metrics and video after runner setup.
    if mode == "eval":
        obs, _ = wrapped.reset()
    else:
        base.reset()
    initial = base.land.completed.clone()
    for _ in range(base.max_episode_length):
        if not app.is_running():
            raise RuntimeError("Simulation stopped before evaluation completed")
        env_zero_active = base.land.completed[0] == initial[0]
        with torch.inference_mode():
            if mode == "eval":
                obs, _, _, _ = wrapped.step(policy(obs))
            else:
                base.step(torch.zeros((base.num_envs, 12), device=base.device))
        if writer is not None and env_zero_active:
            capture()
        if (base.land.completed > initial).all():
            break
    if not (base.land.completed > initial).all():
        raise RuntimeError("Not all evaluation episodes completed")
    if base.debug_dump is not None:
        base.debug_dump.save()  # fsync NPZ before any writer/env/app close or exit
    result = summarize(base, args.height, args.crouch_stretch, mode)
    result["controller"] = "learned" if mode == "eval" else args.controller
    result["policy_kp"] = cfg.policy_kp
    result["policy_kd"] = cfg.policy_kd
    result["handover_blend_s"] = cfg.handover_blend_s
    result["episode_length_s"] = cfg.episode_length_s
    result["handover_condition"] = condition
    result["takeoff_ranges"] = {name: getattr(cfg, name) for name in (
        "takeoff_dvx_range", "takeoff_dvy_range", "takeoff_dvz_range",
        "takeoff_roll_rate_range", "takeoff_pitch_rate_range", "takeoff_yaw_rate_range",
        "takeoff_pitch_offset_range", "handover_delay_range")}
    result["checkpoint"] = str(Path(args.checkpoint).expanduser().resolve()) if mode == "eval" else None
    result["physics_hz"] = 200
    result["policy_hz"] = 50
    result["load_window"] = "settle + replay + policy/pose hold through first termination/timeout"
    result["saturation_definition"] = "fraction of 200 Hz samples with any computed effort clipped by hard URDF effort cap"
    result["flight_time_definition"] = "true all-feet lift-off to first foot force >5 N, including replay delay; null without touchdown"
    result["landing_load_window"] = "front/rear calf peaks and rear-air from lift-off; nose-down peak from first touchdown"
    result["spawn_jitter_m"] = cfg.spawn_jitter
    result["seed"] = args.seed
    result["nominal_dynamics"] = mode == "check" or args.nominal
    # Commit JSON and table *before* video finalization or simulator shutdown.
    write_json(args.out, result)
    text = table([result], mode)
    Path(args.out).with_suffix(".txt").write_text(text)
    print(text, end="", flush=True)
    if writer is not None:
        writer.close()  # finish mp4 now; never rely on RecordVideo/env.close
    sys.stdout.flush()
    sys.stderr.flush()
    # Isaac teardown has hung on this machine. Outputs and MP4 are already
    # finalized; intentionally bypass env.close/app.close and Python destructors.
    os._exit(0)


def main(mode):
    parser = argparse.ArgumentParser(description="Go2 replay check" if mode == "check" else "Go2 landing policy evaluation")
    parser.add_argument("--heights", type=numbers, default=numbers("0,0.1,0.2,0.3,0.4,0.5"))
    parser.add_argument("--stretches", type=numbers, default=numbers("1,3") if mode == "check" else numbers("3"))
    parser.add_argument("--checkpoint", required=mode == "eval")
    parser.add_argument("--controller", choices=("replay-hold", "default-pose"), default="replay-hold",
                        help="Check only: hold last replay target, or zero-action default stance using training PD/blend.")
    parser.add_argument("--trajectory", default=DEFAULT_TRAJECTORY)
    parser.add_argument("--recorded_travel", type=float, default=0.5, help="Measured flat-ground displacement used by spawn geometry [m].")
    parser.add_argument("--num_envs", type=int, default=1 if mode == "check" else 64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", help="Accepted for consistency; these scripts always run headless.")
    parser.add_argument("--out", default="land_replay.json" if mode == "check" else "land_eval.json")
    parser.add_argument("--video", action="store_true", help="Env 0 including the reset-time replay; MP4 beside each case JSON.")
    parser.add_argument("--debug_dump", metavar="PATH",
                        help="Save every physics tick to NPZ (check only; one height/stretch, num_envs=1, no video).")
    parser.add_argument("--nominal", action="store_true", help="Disable all takeoff perturbations, handover delay, and friction/mass randomization (check always does).")
    parser.add_argument("--handover_condition", choices=("randomized", "nominal", "real-like"), default="randomized",
                        help="Eval: nominal has no takeoff perturbation or delay; real-like fixes dvz=.9, dvx=.1, delay=.035, all other deltas zero. Dynamics randomization remains enabled unless --nominal is used.")
    parser.add_argument("--timeout", type=float, default=1800, help="Maximum seconds per child process.")
    parser.add_argument("--episode_s", type=float, default=None, help="Override the 4 s episode length (e.g. longer videos).")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--height", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--crouch_stretch", type=float, default=3.0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.num_envs < 1 or args.timeout <= 0 or args.recorded_travel <= 0
            or any(not 0 <= h <= 0.5 for h in args.heights)
            or any(s < 1 for s in args.stretches)):
        parser.error("Invalid heights, stretches, num_envs, travel, or timeout")
    if mode == "eval" and not Path(args.checkpoint).expanduser().is_file():
        parser.error("Checkpoint file does not exist")
    if mode == "eval" and args.controller != "replay-hold":
        parser.error("--controller is for check_land_replay.py; eval_land.py uses the checkpoint")
    if args.nominal and args.handover_condition == "real-like":
        parser.error("--nominal conflicts with --handover_condition real-like")
    if mode == "check" and args.handover_condition != "randomized":
        parser.error("--handover_condition is for eval_land.py; check always uses nominal handover")
    if args.debug_dump and (mode != "check" or args.num_envs != 1 or args.video
                           or (not args.worker and (len(args.heights) != 1 or len(args.stretches) != 1))):
        parser.error("--debug_dump requires check mode, one height/stretch, --num_envs 1, and no --video")
    if args.worker:
        try:
            run_worker(args, mode)
        except Exception:
            # Keep the traceback (and its env references) alive until hard exit;
            # exception unwinding must not fall into Isaac's hanging teardown.
            import traceback
            traceback.print_exc()
            if active_debug_dump is not None:
                try:
                    active_debug_dump.save(status="error: partial trace")
                except Exception:
                    traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        return
    out = Path(args.out).expanduser().resolve()
    cases = out.with_name(out.stem + "_cases")
    cases.mkdir(parents=True, exist_ok=True)
    report = {"mode": mode, "results": []}
    for height in args.heights:
        for stretch in args.stretches:
            tag = f"h{height:.3f}_s{stretch:.3f}".replace(".", "p")
            case = cases / f"{tag}.json"
            cmd = [sys.executable, str(Path(sys.argv[0]).resolve()), "--worker", "--height", str(height),
                   "--crouch_stretch", str(stretch), "--num_envs", str(args.num_envs),
                   "--seed", str(args.seed), "--device", args.device,
                   "--handover_condition", args.handover_condition,
                   "--trajectory", args.trajectory, "--recorded_travel", str(args.recorded_travel), "--out", str(case)]
            if args.checkpoint:
                cmd += ["--checkpoint", str(Path(args.checkpoint).expanduser().resolve())]
            if mode == "check":
                cmd += ["--controller", args.controller]
            if args.video:
                cmd.append("--video")
            if args.episode_s:
                cmd += ["--episode_s", str(args.episode_s)]
            if args.nominal:
                cmd.append("--nominal")
            if args.debug_dump:
                cmd += ["--debug_dump", str(Path(args.debug_dump).expanduser().resolve())]
            print(f"[LAND] {mode}: height={height:.2f}, stretch={stretch:.1f}; log={case.with_suffix('.log')}", flush=True)
            with case.with_suffix(".log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            if result.returncode:
                raise RuntimeError(f"Case failed ({result.returncode}); inspect {case.with_suffix('.log')}")
            report["results"].append(json.loads(case.read_text()))
            write_json(out, report)
            out.with_suffix(".txt").write_text(table(report["results"], mode))
    print(table(report["results"], mode), end="", flush=True)
    print(f"[LAND] saved {out} and {out.with_suffix('.txt')}", flush=True)
