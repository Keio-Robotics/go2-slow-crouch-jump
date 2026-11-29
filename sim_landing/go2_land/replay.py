"""Pure numpy replay/geometry helpers; no Isaac imports or input-file writes."""
from pathlib import Path

import os

import numpy as np

SDK_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL")
                  for joint in ("hip", "thigh", "calf"))
DEFAULT_TRAJECTORY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "jump01_replay.npz")
PLATFORM_WIDTH = 2.0  # ample box behind the stance; reuse deterministic MeshBox generator
EDGE_X = PLATFORM_WIDTH / 2


def sdk_to_asset(joint_names):
    """Indices for indexing SDK arrays into *verified runtime* articulation order."""
    if len(joint_names) != 12 or len(set(joint_names)) != 12 or set(joint_names) != set(SDK_NAMES):
        raise ValueError(f"Expected exactly the 12 Go2 SDK joints, got {joint_names}")
    return np.array([SDK_NAMES.index(name) for name in joint_names], dtype=np.int64)


def warp_time(elapsed, stretch, crouch_end):
    """Return recording time and velocity scaling; only crouch time is stretched."""
    u, s = np.broadcast_arrays(np.asarray(elapsed), np.asarray(stretch))
    if np.any(~np.isfinite(s)) or np.any(s < 1) or crouch_end <= 0:
        raise ValueError("stretch must be finite and >=1; crouch duration must be positive")
    crouch = u < s * crouch_end - 1e-10
    return np.where(crouch, np.maximum(u, 0) / s, crouch_end + u - s * crouch_end), np.where(crouch, 1 / s, 1)


def spawn_distance(travel=0.5, front_extent=0.18, rear_extent=0.18,
                   foot_margin=0.02, jitter=0.03, landing_margin=0.01):
    """Base-to-edge distance satisfying initial front and final rear clearance.

    Solve front+margin+jitter <= d <= travel-rear-landing_margin-jitter.
    The nominal 0.5 m recording gives d=0.255 m. Fail on infeasible geometry
    rather than silently spawning unsupported feet. Extents are measured in sim.
    """
    values = (travel, front_extent, rear_extent, foot_margin, jitter, landing_margin)
    if any(not np.isfinite(x) or x < 0 for x in values):
        raise ValueError("Distances must be finite and nonnegative")
    lo = front_extent + foot_margin + jitter
    hi = travel - rear_extent - landing_margin - jitter
    if hi < lo:
        raise ValueError(f"No supported spawn clears all feet: need travel >= {lo + rear_extent + landing_margin + jitter:.3f} m; got {travel:.3f}")
    return (lo + hi) / 2


class Replay:
    def __init__(self, path=DEFAULT_TRAJECTORY):
        with np.load(Path(path).expanduser(), allow_pickle=False) as data:
            for name in ("t", "q", "dq", "tau", "tau_stand", "tau_hold"):
                setattr(self, name, np.array(data[name], dtype=np.float64))
            self.ic = int(data["i_crouch_end"])
        if (self.t.ndim != 1 or len(self.t) < 3 or not np.isfinite(self.t).all() or not np.all(np.diff(self.t) > 0)
                or abs(self.t[0]) > 1e-6 or not 0 < self.ic < len(self.t) - 1):
            raise ValueError("Malformed replay timestamps/crouch index")
        for name in ("q", "dq", "tau"):
            a = getattr(self, name)
            if a.shape != (len(self.t), 12) or not np.isfinite(a).all():
                raise ValueError(f"Malformed replay {name}")
        for name in ("tau_stand", "tau_hold"):
            if getattr(self, name).shape != (12,) or not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"Malformed replay {name}")
        self.tc = float(self.t[self.ic])
        # Hold ends at sustained motion: RMS joint speed >1 rad/s for >=20 ms,
        # after at least 0.10 s at the bottom. Excludes the initial crouch residual.
        moving = np.sqrt(np.mean(self.dq ** 2, axis=1)) > 1.0
        candidates = np.flatnonzero((self.t > self.tc + 0.10) & moving)
        self.thrust_time = None
        for i in candidates:
            end = np.searchsorted(self.t, self.t[i] + 0.02)
            if end < len(self.t) and moving[i:end + 1].all():
                self.thrust_time = float(self.t[i])
                break
        if self.thrust_time is None:
            raise ValueError("Cannot detect sustained thrust; inspect recording")

    def sample(self, elapsed, stretch):
        tr, rate = warp_time(elapsed, stretch, self.tc)
        flat = np.asarray(tr).reshape(-1)
        def interp(a):
            return np.stack([np.interp(flat, self.t, a[:, j]) for j in range(12)], axis=-1)
        q, dq, ff = interp(self.q), interp(self.dq), interp(self.tau)
        dq *= np.asarray(rate).reshape(-1, 1)
        p = np.clip(flat / self.tc, 0, 1)[:, None]
        # An unwarped replay must preserve the recorded effort as well as q/dq.
        # Only the slowed crouch needs the quasi-static replacement.
        slow = np.broadcast_to(np.asarray(stretch), np.shape(tr)).reshape(-1) > 1
        ff = np.where(((flat < self.tc) & slow)[:, None],
                      (1 - p) * self.tau_stand + p * self.tau_hold, ff)
        return q, dq, ff

    def thrust_elapsed(self, stretch):
        return self.tc * np.asarray(stretch) + self.thrust_time - self.tc
