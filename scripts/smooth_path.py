"""Time a chain of joint waypoints as one continuous trajectory for arm_server.py `traj`.

The waypoints (raw servo counts) are joined by straight joint-space segments, each run at a
constant speed under its cap; then the motion is smoothed by two centred moving averages:

* the averages of a speed-bounded motion stay speed-bounded (|speed| <= the segment caps);
* the first average, W seconds wide, bounds the acceleration by (largest speed jump) / W, so W is
  chosen from the jumps at the start, the corners and the end;
* the second, short one rounds the acceleration steps off.

Smoothing cuts the corners slightly, so callers re-check the smoothed samples for clearance.
The result starts and ends at rest and passes the server's speed and acceleration checks
(verified here exactly as the server checks them).
"""
import math

import numpy as np

ROUND_S = 0.1          # second (rounding) average, s
A_MARGIN = 0.9         # use this fraction of the acceleration limit when choosing W
V_MARGIN = 0.98        # ... and of the speed limit for the segment speeds


def check(points, dt, v_max, a_max):
    """The server's checks (stream_motion.Motion.validate_traj): speed and acceleration from rest to rest."""
    p = np.vstack([points[:1], points, points[-1:]])
    v = np.diff(p, axis=0) / dt
    a = np.diff(p, n=2, axis=0) / dt ** 2
    return float(np.abs(v).max()), float(np.abs(a).max()), bool(np.abs(v).max() <= v_max and np.abs(a).max() <= a_max)


def time_path(waypoints, caps, v_max, a_max, dt, hold_end_s=0.0):
    """waypoints: list of (5,) raw-count arrays, the first the current position. caps: speed cap per segment
    (counts/s, <= v_max). Returns (points (n,5) floats, segment index per point, duration s)."""
    wps = [np.asarray(w, float) for w in waypoints]
    caps = [min(float(c), v_max) * V_MARGIN for c in caps]
    if len(caps) != len(wps) - 1:
        raise ValueError("one speed cap per segment")
    # Straight segments at constant speed (the slowest joint sets each segment's time).
    t_seg, vel = [], []
    for a, b, c in zip(wps, wps[1:], caps):
        d = np.abs(b - a).max()
        t = d / c if d > 1e-9 else 0.0
        t_seg.append(t)
        vel.append((b - a) / t if t > 0 else np.zeros_like(a))
    keep = [k for k, t in enumerate(t_seg) if t > 0]
    if not keep:
        return np.array([wps[0]]), np.zeros(1, int), 0.0
    jumps = [np.abs(vel[keep[0]]).max(), np.abs(vel[keep[-1]]).max()]
    jumps += [np.abs(vel[b] - vel[a]).max() for a, b in zip(keep, keep[1:])]
    width = max(jumps) / (A_MARGIN * a_max)
    n2 = max(1, int(round(ROUND_S / dt)))
    for _ in range(20):
        n1 = max(1, int(math.ceil(width / dt)))
        pts, seg = _smooth(wps, t_seg, dt, n1, n2, hold_end_s)
        _, _, ok = check(pts, dt, v_max, a_max)
        if ok:
            return pts, seg, (len(pts) - 1) * dt
        width *= 1.2
    raise ValueError("could not time the path within the speed and acceleration limits")


def _smooth(wps, t_seg, dt, n1, n2, hold_end_s):
    ends = np.cumsum([0.0] + t_seg)
    total = ends[-1]
    n = int(math.ceil(total / dt)) + 1
    t = np.minimum(np.arange(n) * dt, total)
    idx = np.clip(np.searchsorted(ends, t, side="right") - 1, 0, len(t_seg) - 1)
    raw = np.empty((n, len(wps[0])))
    for k in range(n):
        i = idx[k]
        while i < len(t_seg) - 1 and t_seg[i] == 0:
            i += 1
        f = 0.0 if t_seg[i] == 0 else min(1.0, (t[k] - ends[i]) / t_seg[i])
        raw[k] = wps[i] + (wps[i + 1] - wps[i]) * f
        idx[k] = i
    pad = n1 + n2
    tail = pad + int(round(hold_end_s / dt))
    x = np.vstack([np.repeat(raw[:1], pad, 0), raw, np.repeat(raw[-1:], tail, 0)])
    sx = np.repeat(np.r_[idx[:1], idx, idx[-1:]][[0]], pad).tolist() + idx.tolist() + [idx[-1]] * tail
    y = _box(_box(x, n1), n2)
    off = (n1 - 1) / 2 + (n2 - 1) / 2            # output sample m is centred on padded input m + off
    seg = np.array([sx[min(len(sx) - 1, int(round(m + off)))] for m in range(len(y))])
    # Trim the rest at both ends (keep one sample of each).
    moving = np.where(np.abs(np.diff(y, axis=0)).max(axis=1) > 1e-9)[0]
    lo, hi = (moving[0], moving[-1] + 1) if len(moving) else (0, 0)
    hi = min(len(y) - 1, hi + int(round(hold_end_s / dt)))
    y, seg = y[lo:hi + 1], seg[lo:hi + 1]
    y[0], y[-1] = wps[0], wps[-1]   # exact ends (the averages reach them only to rounding)
    return y, seg


def _box(x, n):
    if n <= 1:
        return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    return (c[n:] - c[:-n]) / n
