"""Landing control/reward math, usable on CPU without Isaac imports."""
import torch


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
    upright = torch.exp(-tilt.square() / 0.25)
    standing = upright * torch.exp(-((height - stand_height) / 0.08).square())
    return upright, standing
