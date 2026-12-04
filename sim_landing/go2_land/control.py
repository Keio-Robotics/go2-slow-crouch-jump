"""Landing control/reward math, usable on CPU without Isaac imports."""
import torch


def sample_replay_torch(elapsed, stretch, crouch_end, times, values, tau_stand, tau_hold):
    """Device-side equivalent of Replay.sample; values has shape [frames, 3, joints]."""
    crouch = elapsed < stretch * crouch_end - 1e-10
    tr = torch.where(crouch, elapsed.clamp_min(0) / stretch,
                     crouch_end + elapsed - stretch * crouch_end)
    rate = torch.where(crouch, 1 / stretch, 1)
    tr = tr.clamp(times[0], times[-1]).contiguous()
    hi = torch.searchsorted(times, tr).clamp(1, len(times) - 1)
    lo = hi - 1
    alpha = (tr - times[lo]) / (times[hi] - times[lo])
    result = torch.lerp(values[lo], values[hi], alpha[:, None, None])
    q, dq, ff = result.unbind(1)
    p = (tr / crouch_end).clamp(0, 1)[:, None]
    ff = torch.where(((tr < crouch_end) & (stretch > 1))[:, None],
                     (1 - p) * tau_stand + p * tau_hold, ff)
    return q, dq * rate[:, None], ff


def perturb_takeoff(root, cfg):
    """Add heading-aligned velocity/rate deltas and a local pitch quaternion.

    Root state is Isaac's world-frame [position, quaternion wxyz, linear, angular].
    Positive pitch rotates the forward axis down (nose-down).
    """
    def draw(name):
        low, high = getattr(cfg, name)
        return torch.empty(len(root), device=root.device).uniform_(low, high)
    w, x, y, z = root[:, 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    c, s = yaw.cos(), yaw.sin()
    forward, lateral = draw("takeoff_dvx_range"), draw("takeoff_dvy_range")
    root[:, 7] += c * forward - s * lateral
    root[:, 8] += s * forward + c * lateral
    root[:, 9] += draw("takeoff_dvz_range")
    roll, pitch = draw("takeoff_roll_rate_range"), draw("takeoff_pitch_rate_range")
    root[:, 10] += c * roll - s * pitch
    root[:, 11] += s * roll + c * pitch
    root[:, 12] += draw("takeoff_yaw_rate_range")
    half = draw("takeoff_pitch_offset_range") / 2
    a, b = half.cos(), half.sin()
    root[:, 3:7] = torch.stack((w * a - y * b, x * a - z * b,
                               y * a + w * b, z * a + x * b), dim=-1)
    return root


def landing_target(handover, desired, age_s, blend_s, limits):
    """Blend the last replay command into a bounded default-pose residual.

    Age is the per-environment handover clock, also available on the real robot.
    This changes only post-handover position commands, not the replay or state.
    """
    desired = desired.clamp(min=limits[..., 0], max=limits[..., 1])
    alpha = (age_s / blend_s).clamp(0, 1) if blend_s > 0 else torch.ones_like(age_s)
    alpha = alpha.square() * (3 - 2 * alpha)  # smoothstep
    return torch.lerp(handover, desired, alpha[:, None])


def pd_effort(target, q, dq, kp, kd):
    return kp * (target - q) - kd * dq


def posture_quality(tilt, height, stand_height):
    """Dense upright and standing scores; leaning heaps must not earn full height."""
    upright = torch.exp(-tilt.square() / 0.02)  # sigma ~8 deg; 0.25 gave 0.88 of full reward at 10 deg nose-down
    standing = upright * torch.exp(-((height - stand_height) / 0.08).square())
    return upright, standing
