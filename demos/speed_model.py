"""A simulated arm server that follows like the real SO-101 arms (2026-12-17, speed maxing). Simulation only.

connected_sim.SimArmClient puts every point exactly where it is sent, so in the simulator every speed passes. SpeedArm
adds what the real arm does, fitted to the left arm's air sweeps 002416 (100/100) and 003900 (150/300):

1. Each joint trails its goal (first order, TAU seconds), and cannot turn faster than TOP_FRACTION x the servo cap
   (November air tests: 117 counts/s with cap 180, 158 with cap 250). Trajectory paths use where the joints really
   are, so a lagging arm cuts corners in the simulator as it would on the table.
2. The motor server's tracking stop: trajectories stop when a joint is further than track_base (lift 100, elbow 110)
   + 0.4 x the commanded speed behind, ordinary moves when it is further than multi_joint.track_limit_raw.
   The error counted is the trailing plus SAG_RAW (the 99.9th percentile of what the trailing alone does not
   explain), which gives 65 % on run 002416 (real 66 %) and 82 % on run 003900 (real 52 %): cautious above 100.
3. Ordinary moves take their real time: smoothstep, peak = multi_joint.max_speed_raw_per_s, plus settling.

install(sim, level) sets the limits in sim.motion (in memory, never motion.json) and the client class."""
import numpy as np

from scripts import connected_sim as cs

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TAU = np.array([0.23, 0.45, 0.23, 0.31, 0.19])     # s, the slower of the two fits per joint
SAG_RAW = np.array([13, 26, 30, 24, 4], float)     # counts beyond the trailing (pose dependent sag)
TOP_FRACTION = 0.63
SETTLE_RAW = 10
STATS = []          # one dict per motion: label, kind, seconds, ratio (cautious), ratio_lag (trailing only), joint

# Limits per level. Servo cap at most 360 (motor server); streaming at most cap / 1.2 and at most streaming.fast
# (raised with it here: above 200 the operator would have to raise streaming.fast too, the Speeds card does not).
LEVELS = {
    "left_now": dict(servo=250, register=3, travel=100, stream=(150, 300)),
    "right_now": dict(servo=150, register=1, travel=100, stream=(20, 100)),
    "right_100": dict(servo=150, register=1, travel=100, stream=(100, 100)),
    "s150": dict(servo=250, register=3, travel=150, stream=(150, 300)),
    "s200": dict(servo=360, register=6, travel=150, stream=(200, 600)),
    "s200_t200": dict(servo=360, register=6, travel=200, stream=(200, 600)),
    "s200_d30": dict(servo=360, register=6, travel=150, stream=(200, 600), descend=30),   # descents: time only
    "s200_d40": dict(servo=360, register=6, travel=150, stream=(200, 600), descend=40),   # (contact not judged)
    "s250": dict(servo=360, register=10, travel=200, stream=(250, 1000)),
    "s300": dict(servo=360, register=20, travel=240, stream=(300, 2000)),
    # 2026-12-17 speed ladder, what if (simulation only): a tracking stop is recorded (stopped) but the motion goes on,
    # so the time at each level is known. Above 360 the motor server refuses the cap: these show what faster servos
    # (or a changed server) would give. 3072 counts/s = the ST3215 12 V catalog speed with no load (0.222 s / 60 deg).
    "x250": dict(servo=360, register=10, travel=200, stream=(250, 1000), nostop=True),
    "x300": dict(servo=360, register=20, travel=240, stream=(300, 2000), nostop=True),
    "x720": dict(servo=720, register=50, travel=480, stream=(600, 5000), nostop=True),
    "x1440": dict(servo=1440, register=100, travel=960, stream=(1200, 10000), nostop=True),
    "x3072": dict(servo=3072, register=254, travel=2048, stream=(2560, 25400), nostop=True),
    # the same with the lifting limit measured in November (lift, elbow and wrist reached about 146 counts/s lifting
    # the arm at 300 commanded, run 20261126-125238-air-fast): the load, not the servo cap, sets their top speed
    "x3072_load": dict(servo=3072, register=254, travel=2048, stream=(2560, 25400), nostop=True,
                       load_top=(None, 146, 146, 146, None)),
}
NOSTOP = False
LOAD_TOP = None


def install(sim, level):
    global NOSTOP, LOAD_TOP
    lv = LEVELS[level]
    NOSTOP = bool(lv.get("nostop"))
    LOAD_TOP = None if lv.get("load_top") is None else np.array([np.inf if x is None else x for x in lv["load_top"]])
    for arm in sim.motion:
        m = sim.motion[arm]
        m["acceleration_raw"] = lv["register"]
        mj = m["multi_joint"]
        mj["servo_speed_raw"], mj["max_speed_raw_per_s"] = lv["servo"], lv["travel"]
        st = m["streaming"]
        st["max_speed_raw_per_s"], st["max_accel_raw_per_s2"] = lv["stream"]
        f = st.setdefault("fast", {})
        f["max_speed_raw_per_s"] = max(f.get("max_speed_raw_per_s", 0), lv["stream"][0])
        if "descend" in lv:
            m["grasp"]["descend_speed_raw_per_s"] = lv["descend"]
    cs.SimArmClient = SpeedArm         # isolate_hardware hands this class to every grasp_tile copy
    return lv


def follow(start, goal_pts, top, dt):
    """Joint positions trailing goal_pts from start."""
    out, x, k = np.empty_like(goal_pts), np.asarray(start, float).copy(), dt / (TAU + dt)
    for i, g in enumerate(goal_pts):
        x = x + np.clip(k * (g - x), -top * dt, top * dt)
        out[i] = x
    return out


def server_rules(client, dt, points, slow_from):
    """The motor server's own checks of a trajectory (stream_motion.validate_traj): start, speed, acceleration."""
    st = client.cfg["streaming"]
    P = np.array([[p["q"][j] for j in ARM] for p in points], float)
    far = np.abs(P[0] - client._now())
    if far.max() > 20:
        raise ValueError(f"ValueError: trajectory starts {far.max():.0f} counts from the arm ({ARM[int(far.argmax())]})")
    Z = np.vstack([P[:1], P, P[-1:]])
    v, a = np.abs(np.diff(Z, axis=0)).max(1) / dt, np.abs(np.diff(Z, 2, axis=0)).max(1) / dt ** 2
    if v.max() > st["max_speed_raw_per_s"] + 1e-6 or a.max() > st["max_accel_raw_per_s2"] + 1e-6:
        raise ValueError(f"ValueError: trajectory at {v.max():.0f} counts/s, {a.max():.0f} counts/s^2")
    if slow_from is not None:
        if v[slow_from + 1:].max() > client.cfg["grasp"]["descend_speed_raw_per_s"] * (1 + 1e-6):
            raise ValueError("ValueError: the slow part is too fast")
        if (len(P) - 1 - slow_from) * dt < 1.5:
            raise ValueError("ValueError: the slow segment must last at least 1.5 s")


def stream_log(arm, dt, goals, pos):
    """The motor server's stream log for a simulated trajectory (rows: t, written goal, read position, target), so the fast
    hu push can measure its stroke and learn the arm's lag from it (scripts/hu_fast.FastPush.measure_stroke)."""
    import atexit
    import json
    import os
    import tempfile
    rows = [[round(i * dt, 3), [float(v) for v in g], [float(v) for v in x], [float(v) for v in g], None, None]
            for i, (g, x) in enumerate(zip(goals, pos))]
    fd, path = tempfile.mkstemp(prefix=f"stream-sim-{arm}-", suffix=".json")
    with open(fd, "w") as f:
        json.dump(dict(dt=dt, rows=rows), f)
    atexit.register(lambda: os.path.exists(path) and os.remove(path))     # read by the push right after, then not needed
    return path


class SpeedArm(cs.SimArmClient):
    def _top(self):
        top = np.full(len(ARM), TOP_FRACTION * self.cfg["multi_joint"]["servo_speed_raw"])
        return top if LOAD_TOP is None else np.minimum(top, LOAD_TOP)

    def _now(self):
        return np.array([self.sim.raw[self.arm][j] for j in ARM], float)

    def _traj(self, dt, points, label=None, settle=True, log_dir=None, contact=None, slow_from=None):
        if not self.holding or not self.hello["streaming"]:
            return super()._traj(dt, points, label, settle, log_dir, contact, slow_from)
        server_rules(self, dt, points, slow_from)
        st = self.cfg["streaming"]
        over = st.get("track_limit_overrides_raw") or {}
        base = np.array([over.get(j, st["track_base_raw"]) for j in ARM], float)
        G = np.array([[p["q"][j] for j in ARM] for p in points], float)
        if settle:                     # the server corrects at the end until the joints are there
            G = np.vstack([G, np.repeat(G[-1:], int(3.0 / dt), 0)])
        hang = getattr(self.sim, "traj_sag", None)     # {arm: counts} the arm hangs under its goals, low and stretched out
        now = self._now()
        if getattr(self.sim, "real_lag", None) is not None:       # fitted to the real arms' fast hu (configs/hu_fast_lag.json)
            from scripts import hu_fast
            X = hu_fast.follow(self.sim.real_lag[self.arm], G, now, dt)
        elif hang is None:
            X = follow(now, G, self._top(), dt)
        else:
            m = self.sim.belief[self.arm]
            w = np.array([np.clip((110.0 - m.tip(m.q(dict(zip(ARM, g))))[2] * 1000) / 50.0, 0, 1) for g in G])
            X = follow(now, G + w[:, None] * np.asarray(hang[self.arm], float), self._top(), dt)
        vel = np.abs(np.gradient(G, dt, axis=0)) if len(G) > 2 else np.zeros_like(G)
        lim = base + st["track_per_speed_s"] * vel
        lag = np.abs(X - G)
        ratio, ratio_lag = (lag + (0 if getattr(self.sim, "real_lag", None) is not None else SAG_RAW)) / lim, lag / lim
        n = len(points)
        if settle:                     # stop the settle once within tolerance
            done = np.where(np.abs(X - G[-1]).max(1) <= SETTLE_RAW)[0]
            done = done[done >= n - 1]
            n = (done[0] + 1) if len(done) else len(G)
        bad = np.where(ratio[:n].max(1) > 1.0)[0]
        stop = int(bad[0]) if len(bad) else None
        would_stop = stop is not None
        if NOSTOP:
            stop = None                # what if: record it, go on
        upto = n if stop is None else stop + 1
        STATS.append(dict(label=label, kind="traj", seconds=round(upto * dt, 2), ratio=round(float(ratio[:upto].max()), 2),
                          ratio_lag=round(float(ratio_lag[:upto].max()), 2),
                          joint=ARM[int(np.unravel_index(ratio[:upto].argmax(), ratio[:upto].shape)[1])],
                          stopped=would_stop))
        if slow_from is not None and contact:        # the server's contact check: lag against its baseline after 1 s
            b = slow_from + int(round(1.0 / dt))
            js = [ARM.index(j) for j in contact["joints"]]
            drift = np.abs((X - G)[b:len(points), js] - (X - G)[b, js]).max() if b < len(points) else 0.0
            STATS[-1]["contact_drift"] = round(float(drift), 1)
            if drift > contact["delta"]:
                raise cs.SimStop(f"false contact: lag changed by {drift:.0f} counts during {label}")
        real = []
        for k in range(upto):
            pt = {"q": {j: float(X[k, i]) for i, j in enumerate(ARM)}}
            src = points[min(k, len(points) - 1)]
            if "g" in src:
                pt["g"] = src["g"]
            real.append(pt)
        r = super()._traj(dt, real, label, settle, log_dir, contact, slow_from)
        if getattr(self.sim, "real_lag", None) is not None and isinstance(r, dict):
            r.setdefault("summary", {})["log"] = stream_log(self.arm, dt, G[:upto], X[:upto])
        if stop is not None and r.get("ok", True) and not r.get("contact"):
            j = ARM[int(ratio[stop].argmax())]
            raise cs.SimStop(f"tracking: {j} {lag[stop][ARM.index(j)] + SAG_RAW[ARM.index(j)]:.0f} counts behind "
                             f"(limit {lim[stop][ARM.index(j)]:.0f}) during {label}")
        return r

    def _move(self, goal, speed=None, contact=None, settle=True, gripper=None):
        if not self.holding:
            return super()._move(goal, speed, contact, settle, gripper)
        mj = self.cfg["multi_joint"]
        v = min(float(speed or mj["max_speed_raw_per_s"]), mj["max_speed_raw_per_s"])
        a = self._now()
        b = np.array([goal[j] for j in ARM], float)
        dist = np.abs(b - a).max()
        T = 1.5 * dist / v if dist > 0 else 0.0
        dt = 0.02
        n = max(1, int(np.ceil(T / dt)))
        u = np.arange(1, n + 1) / n
        G = a + (b - a) * (u * u * (3 - 2 * u))[:, None]
        G = np.vstack([G, np.repeat(G[-1:], int(3.0 / dt), 0)])
        X = follow(a, G, self._top(), dt)
        over = mj.get("track_limit_overrides_raw") or {}
        lim = np.array([over.get(j, mj["track_limit_raw"]) for j in ARM], float)
        lag = np.abs(X - G)
        ratio = (lag + SAG_RAW) / lim
        done = np.where(np.abs(X - b).max(1) <= SETTLE_RAW)[0]
        done = done[done >= n - 1]
        m = (done[0] + 1) if (settle and len(done)) else n
        seconds = m * dt
        bad = np.where(ratio[:n].max(1) > 1.0)[0]
        STATS.append(dict(label=f"move{'' if speed is None else f' at {speed:.0f}'}", kind="move", seconds=round(seconds, 2),
                          ratio=round(float(ratio[:n].max()), 2), ratio_lag=round(float((lag / lim)[:n].max()), 2),
                          joint=ARM[int(np.unravel_index(ratio[:n].argmax(), ratio[:n].shape)[1])],
                          stopped=bool(len(bad)) and not contact))
        if len(bad) and not contact and not NOSTOP:
            k = int(bad[0])
            j = int(ratio[k].argmax())
            raise cs.SimStop(f"tracking: {ARM[j]} {lag[k, j] + SAG_RAW[j]:.0f} counts behind (limit {lim[j]:.0f}) in a move")
        clock = self.sim.clock
        r = super()._move(goal, speed, contact, settle, gripper)
        if r.get("ok", True) and not r.get("contact"):          # the parent advanced dist / v, the real move takes longer
            self.sim.advance(max(0.0, seconds - (self.sim.clock - clock)))
        return r
