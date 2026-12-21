"""Fast hu pushes (2026-12-17, operator: "yes build fast push", no contact check during the push itself).

The first real hu with both arms took about 50 s per tile: six contact checked stop and go moves at 20 counts/s. Here a
tile is two trajectories at the saved streaming limits (no limit is changed):

  lower    from above the tile to in front of its face. The last part (from SLOW_FROM_MM, above the tile tops) runs at
           the saved descent speed with the motor server's contact check, as before.
  push     the push, a full stop at its end, and straight up again. No contact check (approved 2026-12-17). STOP and
           the server's tracking stop stay active, as in every trajectory.

One wrist camera look per tile stays. The travel to the next tile is its own trajectory, after the two arm gate.

plan_lower_push and plan_above are plain functions of the arm models. They run in the planning process
(hu_plan_worker), because the dashboard's camera threads slow such work down many times. Every 20 ms sample is checked
before anything is sent: jaw tips, links, the other arm. FastPush is a mixin for hu_push.HuPush. When a trajectory can
not be made or the server refuses it before moving, the push falls back on the old steps (log: fast_off).

Sag: a moving arm hangs under its goals by up to 23 counts (elbow). The stop and go moves corrected that at every stop.
Here the goals carry `lead` (goal minus measured joints at the end of the last lowering), at most LEAD_MAX_RAW.

Lag: in the first real run (20261217-171706) the right elbow trailed its goal by 50 counts in the push, the left one by
30. At tile height the right jaws came only 9 to 10 mm past the face instead of 18, and ran 4 mm low. The push goals now
run ahead by each arm's own measured lag (configs/hu_fast_lag.json, ahead()), and a push whose predicted stroke is still
short or at the wrong height is not sent.

Learning lag (2026-12-17, operator "sure" to a height correction): from 21:48 the left shoulder lift followed its goals
with about 40 ms of lag instead of about 180 (the right one in one run too), so the goals ran too far ahead and the jaw
tips sank to 16 mm at H07 (planned 25), and H07 stayed standing. The lag changes between runs, so after every push the
measured motion gives each moving joint a factor on its lag time (fit_scale), and the next push of that arm is planned
with it. Offline on every real push of 2026-12-17 this put the lowest jaw tip within about 0.5 mm of the measured one."""
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts import grasp_tile as gt
from scripts import hu_push as hp
from scripts import smooth_path

ARM = gt.ARM
SLOW_FROM_MM = 35.0       # the slow contact checked part starts here: its baseline (1 s, about 3.5 mm) ends above 30 mm
LINE_STEP_MM = 4.0        # one IK solution every this far along a straight tip line
LEAD_MAX_RAW = 16         # sag correction per joint (the server wants a start within 20 counts of the arm)
STROKE_HOLD_S = 0.2       # the goal rests this long at the end of the push, so the trailing arm finishes the stroke
ARRIVE_HOLD_S = 0.2       # ... and above a tile, before the camera look
CORRECT_MM = 3.0          # a larger sideways correction (or CORRECT_ROLL) is made above the tiles first
CORRECT_ROLL = np.deg2rad(3)
CHECK_RAW = 12.0          # blended samples this far apart are checked against the other arm
STILL_RAW, STILL_S = 2, 1.0   # before a look: joints that move no more than this between two reads are still
SHORT_MM = 12.0           # a measured stroke that ends less than this past the face may leave the tile standing
HIGH_MM = 29.0            # ... and so may jaw tips this high at the face
LOW_MM = 18.0             # jaw tips lower than this come near the 14 mm high tiles already down
PUSH_BELOW_MM = 30.0      # ... counted while the jaw tips are still lower than the tile top, not on the way up
WANT_MM, WANT_Z_MM = 15.0, (22.0, 28.5)     # predicted stroke past the face and tip height during it
LAG_FILE = Path(__file__).resolve().parents[1] / "configs/hu_fast_lag.json"
PACES = ((1.0, 0.8), (0.9, 0.7), (0.8, 0.6), (0.8, 0.45), (0.7, 0.4), (0.6, 0.35), (0.5, 0.3))   # shares of the speed and
                          # acceleration limits for the push path, fastest first: goals that run ahead need some of both
RISE_PACES = ((0.95, 0.85), (0.85, 0.6), (0.7, 0.4))
AHEAD_S = 0.16            # the part that runs ahead is averaged twice over this time
PRELOAD_S = 0.5           # ... and builds up over at least this time, while the jaws stand in front of the tile
PRELOAD_ACCEL = 0.6       # ... longer when it would need more than this share of the acceleration limit


def enabled():
    """The website's combined run pushes fast unless the dashboard was started with HUBOT_SLOW_HU=1."""
    return os.environ.get("HUBOT_SLOW_HU") != "1"


ADAPT_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex: they carry the push. Base and roll hardly move in it
SCALES = np.round(np.arange(0.1, 3.0001, 0.05), 2)     # factors tried on a joint's lag time (tau and delay)
ADAPT_MOVE_RAW = 40       # a joint that moved less than this in the push says nothing about its lag


def lag_of(arm, scale=None):
    """dict of five numbers per joint (tau, delay, friction, sag), or None: not measured for this arm. scale: a factor
    per joint on tau and delay (fit_scale), learned from this run's earlier pushes."""
    try:
        d = json.loads(LAG_FILE.read_text())["arms"][arm]
        lag = {k: np.array(d[k], float) for k in ("tau", "delay", "friction", "sag")}
    except (OSError, ValueError, KeyError):
        return None
    return scaled(lag, scale)


def scaled(lag, scale):
    if scale is None:
        return lag
    k = np.clip(np.asarray(scale, float), SCALES[0], SCALES[-1])
    return dict(lag, tau=lag["tau"] * k, delay=lag["delay"] * k)


def fit_scale(lag, goals, pos, dt):
    """The factor per joint on the lag time that makes follow() closest to how the arm really moved (goals: what the
    motor server wrote, pos: what it read back, both (n, 5)). 1 for a joint that barely moved."""
    goals, pos = np.asarray(goals, float), np.asarray(pos, float)
    out = np.ones(5)
    for j in ADAPT_JOINTS:
        if np.ptp(goals[:, j]) < ADAPT_MOVE_RAW:
            continue
        err = []
        for k in SCALES:
            one = np.ones(5)
            one[j] = k
            err.append(np.abs(follow(scaled(lag, one), goals, pos[0], dt)[:, j] - pos[:, j]).mean())
        out[j] = SCALES[int(np.argmin(err))]
    return out


def follow(lag, goals, start, dt):
    """Where the arm's joints go when it is sent goals (n, 5), from the joints `start`."""
    n, t = len(goals), np.arange(len(goals)) * dt
    g = np.stack([np.interp(t - lag["delay"][j], t, goals[:, j]) for j in range(5)], 1) + lag["sag"]
    out, x, k = np.empty_like(goals), np.asarray(start, float).copy(), dt / (lag["tau"] + dt)
    for i in range(n):
        e = g[i] - x
        x = x + k * np.sign(e) * np.maximum(0, np.abs(e) - lag["friction"])
        out[i] = x
    return out


def ahead(lag, path, lead, dt, stroke, accel):
    """(path, goals, preload points): goals that make the arm itself follow path up to index `stroke` (the end of the push): ahead by the
    lag and the friction, and without the sag. The rise after it only keeps the sag off, its lag does not matter. The
    path gets PRELOAD_S or more of standing still in front, in which the goals build up from path + lead (the first tile
    of a run has no lead yet, so the whole sag has to be built up)."""
    v = np.gradient(path, dt, axis=0)
    way = np.tanh(v / 15.0)
    first = path[min(stroke, len(path)) - 1] - path[0]
    k = max(1, int(round(0.2 / dt)))
    early = np.where(np.abs(path[k] - path[0]) > 1, np.sign(path[k] - path[0]), np.sign(first) * (np.abs(first) > 5))
    way = np.where((np.arange(len(path)) < k)[:, None] & (np.abs(way) < 1), early, way)     # friction of the first motion
    extra = (lag["tau"] + lag["delay"]) * v + lag["friction"] * way
    extra[stroke:] = 0.0
    build = np.abs(extra[0] - lag["sag"] - np.asarray(lead, float)).max()
    n = int(np.ceil(max(PRELOAD_S, np.sqrt(5.8 * build / (PRELOAD_ACCEL * accel))) / dt))     # 5.8: peak of the ramp below
    path = np.vstack([np.repeat(path[:1], n, 0), path])
    extra = np.vstack([np.repeat(extra[:1], n, 0), extra]) - lag["sag"]
    w = max(1, int(round(AHEAD_S / dt)))
    for _ in range(2):                     # two moving averages: the extra part has no jump in speed or acceleration
        c = np.cumsum(np.vstack([np.zeros((1, 5)), np.repeat(extra[:1], w, 0), extra, np.repeat(extra[-1:], w, 0)]), axis=0)
        box = (c[w:] - c[:-w]) / w
        a = w // 2 + 1
        extra = box[a:a + len(path)]
    u = np.clip(np.arange(len(path)) / max(1, n), 0, 1)[:, None]
    ramp = u ** 3 * (10 - 15 * u + 6 * u * u)
    return path, path + np.asarray(lead, float) * (1 - ramp) + extra * ramp, n


class FastOff(Exception):
    """No fast trajectory; nothing has moved."""


def counts(model, q):
    return np.asarray(model.zero, float) + np.asarray(model.sign, float) * np.asarray(q, float)[:5] * gt.CPR


def line(model, q, a, b, roll_to, what):
    """Joint poses along the straight tip line a -> b (mm), without the first one. The wrist turns evenly."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    # the measured roll may sit a count or two under a plan roll at the edge of the reviewed range (real run
    # 20261217-194152, right H08 and H09: 1687 against 1688, so both fell back on the slow steps): start inside it
    r0 = float(np.clip(q[4], *model.limits()[4]))
    n = max(1, int(np.ceil(max(np.linalg.norm(b - a) / LINE_STEP_MM, abs(roll_to - r0) / gt.GLIDE_JUMP))))
    out = []
    for k in range(1, n + 1):
        p = a + (b - a) * k / n
        qn, err, tilt = model.ik(p / 1000, r0 + (roll_to - r0) * k / n, q)
        if err * 1000 > hp.IK_TOL_MM or tilt > hp.MAX_TILT_DEG:
            raise FastOff(f"{what}: {np.round(p).tolist()} mm is out of reach ({err * 1000:.0f} mm, {tilt:.0f} deg)")
        if np.abs(qn - q).max() > 2 * gt.GLIDE_JUMP:
            raise FastOff(f"{what}: the arm would have to change its posture")
        out.append(qn)
        q = qn
    return out


def timed(model, start, poses, caps, lead, lim, hold_s=0.0):
    """(points (n, 5) raw counts, pose index per point) from raw counts `start` through poses, each plus `lead`."""
    for q in poses:
        model.raw(q, margin=hp.RUN_MARGIN)            # ValueError outside the reviewed ranges
    wps = [np.asarray(start, float)] + [counts(model, q) + lead for q in poses]
    v = lim["v"]
    pts, seg, _ = smooth_path.time_path(wps, [v if c is None else c for c in caps], v, lim["a"], lim["dt"], hold_end_s=hold_s)
    return pts, seg


def check_points(model, avoid, pts, floors_mm, what, lead, start_mm=None):
    """Every sample again: jaw tips above floors_mm (one per point), links up, clear of the other arm. The lead is
    taken off (it only makes up for the sag), and the arm without it (sagging) is never judged higher than it is."""
    last = None
    for k, p in enumerate(pts):
        q = np.asarray(model.q({j: p[i] - lead[i] for i, j in enumerate(ARM)}), float)
        z = model.tip(q)[2] * 1000
        low = floors_mm[k] if start_mm is None or k > len(pts) // 4 else min(floors_mm[k], start_mm)
        if z < low - 1.5:
            raise FastOff(f"{what}: jaw tips at {z:.0f} mm (lowest allowed {low:.0f})")
        if last is None or np.abs(p - last).max() >= CHECK_RAW or k == len(pts) - 1:
            last = p
            if model.lowest_link(q) * 1000 < gt.MIN_LINK_PATH_MM:
                raise FastOff(f"{what}: a link would be too close to the table")
            if avoid is not None:
                try:
                    avoid.check([q], what)
                except ValueError as exc:
                    raise FastOff(str(exc)) from exc


def in_ranges(model, pts):
    """Goals kept inside the reviewed ranges (only the lead can have pushed one over)."""
    lo = np.array([model.ranges[j][0] for j in ARM], float)
    hi = np.array([model.ranges[j][1] for j in ARM], float)
    if (pts < lo - LEAD_MAX_RAW).any() or (pts > hi + LEAD_MAX_RAW).any():
        raise FastOff("outside the reviewed joint ranges")
    if (pts < lo).any() or (pts > hi).any():
        raise FastOff("the sag correction would leave the reviewed joint ranges")
    return pts


def plan_lower_push(model, avoid, r):
    """r: xy (mm, where the tile stands in this arm's frame), roll, jaw, room, lying, raw (measured joints), goal (last
    goals sent), lead (5 counts), lim dict(v, a, dt, v_slow). The known wrist roll is planned again for what stands
    there now; only when it does not fit any more are all rolls tried. ValueError: the push can not be planned."""
    xy, seed = np.asarray(r["xy"], float), np.asarray(model.q(dict(zip(ARM, r["raw"]))), float)
    around = dict(room=tuple(r["room"]), lying=tuple(r["lying"]))

    def plan_in(a):
        try:
            return hp.plan_slot(model, xy, seed, r["jaw"], rolls=[float(r["roll"])], avoid=avoid, **a), False
        except ValueError:
            return hp.plan_slot(model, xy, seed, r["jaw"], avoid=avoid, **a), True
    plan, near = None, hp.sweep_near(around["room"], r.get("toward"))
    if near is not None:              # no neighbour stands: plan like the rest of the sweep first (hu_push.SWEEP_ROOM)
        try:
            plan, again = plan_in(dict(around, room=near))
            plan = dict(plan, room=around["room"], planned_room=near)
        except ValueError:
            plan = None
    if plan is None:
        plan, again = plan_in(around)
    out = dict(plan=plan, replanned=again)
    try:
        out.update(_trajectories(model, avoid, r, plan, xy, seed, r.get("lag_scale")))
    except (FastOff, ValueError) as exc:
        out["off"] = str(exc)
    return out


def _trajectories(model, avoid, r, plan, xy, q_now, lag_scale=None):
    lim, lead, roll = r["lim"], np.asarray(r["lead"], float), plan["roll"]
    above, start, end, up = hp.push_points(xy, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])
    tip = np.asarray(model.tip(q_now), float) * 1000
    if tip[2] < SLOW_FROM_MM + 5:
        raise FastOff(f"the jaw tips start at {tip[2]:.0f} mm")
    # lower: (first over to the right place,) down fast to SLOW_FROM_MM, then slowly with the contact check
    poses, caps, floors = [], [], []

    def add(a, b, cap, floor, what):
        got = line(model, poses[-1] if poses else q_now, a, b, roll, what)
        poses.extend(got)
        caps.extend([cap] * len(got))
        floors.extend([floor] * len(got))
    at = tip
    if np.hypot(*(start[:2] - tip[:2])) > CORRECT_MM or abs(roll - q_now[4]) > CORRECT_ROLL:
        over = np.r_[start[:2], max(tip[2], hp.ABOVE_Z_MM - 5)]
        add(at, over, None, min(tip[2], hp.TRAVEL_LOW_MM), "correct above")
        at = over
    down = np.r_[start[:2], SLOW_FROM_MM]
    add(at, down, None, SLOW_FROM_MM - 2, "lower")
    n_fast = len(poses)
    low = hp.PUSH_Z_MM - 2
    add(down, start, lim["v_slow"], low, "lower slowly")
    goal, raw = np.asarray(r["goal"], float), np.asarray(r["raw"], float)
    begin = np.clip(goal, raw - LEAD_MAX_RAW, raw + LEAD_MAX_RAW)
    pts, seg = timed(model, begin, poses, caps, lead, lim)
    in_ranges(model, pts)
    check_points(model, avoid, pts, [floors[s] for s in seg], "lower", lead)
    step = np.abs(np.diff(np.vstack([pts[:1], pts]), axis=0)).max(1) / lim["dt"]
    fast_after = np.maximum.accumulate((step > lim["v_slow"] * (1 + 1e-6))[::-1])[::-1]
    k = next((i for i in range(1, len(pts)) if seg[i] >= n_fast and not fast_after[i]), None)
    if k is None or (len(pts) - 1 - k) * lim["dt"] < gt.SLOW_MIN_S:
        raise FastOff("the slow contact checked part would be too short for the server's contact check")
    q_low = poses[-1]
    out = dict(lower=pts, slow_from=int(k), q_end=None)
    out.update(_push(model, avoid, lim, lead, q_low, xy, start, end, up, roll, lag_scale))
    out["seconds"] = [round(len(pts) * lim["dt"], 2), round(len(out["push"]) * lim["dt"], 2)]
    return out


def _push(model, avoid, lim, lead, q_low, xy, start, end, up, roll, lag_scale=None):
    """push, stop, up: timed separately, so the corner at the end of the stroke is not rounded off. `push` is the path of
    the arm itself, `goals` what is sent for it (ahead by the measured lag, with the lead at its start)."""
    low = hp.PUSH_Z_MM - 2
    push = line(model, q_low, start, end, roll, "push")
    rise = line(model, push[-1], end, up, roll, "up")
    lag, why = lag_of(model.arm, lag_scale), "no pace fits the limits"

    def path(pace, rise_pace, hold):
        one = dict(lim, v=lim["v"] * pace[0], a=lim["a"] * pace[1])
        two = dict(lim, v=lim["v"] * rise_pace[0], a=lim["a"] * rise_pace[1])
        a, _ = timed(model, counts(model, q_low), push, [None] * len(push), 0 * lead, one, hold)
        b, _ = timed(model, a[-1], rise, [None] * len(rise), 0 * lead, two, 0.1)
        return np.vstack([a, b[1:]]), len(a)
    if lag is None:
        both, n = path((1.0, 1.0), (1.0, 1.0), STROKE_HOLD_S)
        check_points(model, avoid, both, [low] * len(both), "push and up", 0 * lead)
        return dict(push=both, stroke=n, goals=both + lead)
    for pace, rise_pace in ((a, b) for a in PACES for b in RISE_PACES):
        both, n = path(pace, rise_pace, STROKE_HOLD_S)
        real_path, goals, n_pre = ahead(lag, both, lead, lim["dt"], n, lim["a"])
        if not smooth_path.check(goals, lim["dt"], lim["v"], lim["a"])[2]:
            why = "the goals that run ahead of the lag would be too fast"
            continue
        try:
            in_ranges(model, goals)
        except FastOff as exc:
            why = str(exc)
            continue
        real = follow(lag, goals, both[0], lim["dt"])
        past, z_face, z_low = stroke_of(model, real, xy)
        if past < WANT_MM or z_low < WANT_Z_MM[0] or z_face > WANT_Z_MM[1]:
            why = f"the push would end {past:.0f} mm past the face, {z_low:.0f} to {z_face:.0f} mm high"
            continue
        check_points(model, avoid, real_path, [low] * len(real_path), "push and up", 0 * lead)
        check_points(model, avoid, real, [low - 1] * len(real), "push and up as the arm follows", 0 * lead)
        return dict(push=real_path, stroke=len(goals) - len(both) + n, goals=goals, pace=[*pace, *rise_pace],
                    preload_s=n_pre * lim["dt"],
                    predicted=dict(past_mm=round(past, 1), z_at_face_mm=round(z_face, 1), low_mm=round(z_low, 1)))
    raise FastOff(why)


def stroke_of(model, raws, xy):
    """(mm past the tile's face while the jaw tips are below PUSH_BELOW_MM, tip height at the face, lowest tip height) of
    joint positions (n, 5)."""
    tips = np.array([model.tip(model.q(dict(zip(ARM, p)))) for p in raws]) * 1000
    past = tips[:, 0] - (float(np.asarray(xy)[0]) - hp.TILE_THICK_MM / 2)
    down = tips[:, 2] < PUSH_BELOW_MM
    if not down.any():
        return -99.0, float(tips[:, 2].min()), float(tips[:, 2].min())
    i = int(np.where(down, past, -1e9).argmax())
    return float(past[i]), float(tips[np.argmin(np.abs(past[:i + 1])), 2]), float(tips[:, 2].min())


def plan_above(model, avoid, r):
    """One trajectory from where the arm is to above a tile. r: raw, goal, lead, p (mm), roll, lim. Straight in joint
    space, or first ABOVE_OUT_MM out over the tiles already down when that passes too near something."""
    q0 = np.asarray(model.q(dict(zip(ARM, r["raw"]))), float)
    lead, goal, raw = np.asarray(r["lead"], float), np.asarray(r["goal"], float), np.asarray(r["raw"], float)
    begin = np.clip(goal, raw - LEAD_MAX_RAW, raw + LEAD_MAX_RAW)
    p, tip, roll = np.asarray(r["p"], float), np.asarray(model.tip(q0), float) * 1000, float(r["roll"])
    out = np.r_[hp.PUSH_DIR * hp.ABOVE_OUT_MM, 0.0]
    why = None
    for route in ([p], [tip + out, p + out, p]):
        try:
            q, poses = q0, []
            for n, b in enumerate(route):
                want = roll if n == len(route) - 1 or len(route) == 1 else float(q0[4]) if n == 0 else roll
                q, err, tilt = model.ik(b / 1000, want, q)
                if err * 1000 > hp.IK_TOL_MM or tilt > hp.MAX_TILT_DEG:
                    raise FastOff(f"above: cannot reach {np.round(b).tolist()} mm")
                poses.append(q)
            pts, _ = timed(model, begin, poses, [None] * len(poses), lead, r["lim"], ARRIVE_HOLD_S)
            in_ranges(model, pts)
            check_points(model, avoid, pts, [hp.TRAVEL_LOW_MM] * len(pts), "above", lead, start_mm=tip[2])
            return dict(points=pts, seconds=round(len(pts) * r["lim"]["dt"], 2), direct=len(route) == 1)
        except (FastOff, ValueError) as exc:
            why = why or str(exc)
    return dict(off=why)


JOBS = dict(lower_push=plan_lower_push, above=plan_above)


class FastPush:
    """Mixin for hu_push.HuPush (after dual_hu_plan.GatedPush, before HuPush): pushes with two trajectories."""
    fast_push = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lead = np.zeros(5)           # goal minus measured joints at the end of the last lowering
        self.goal_sent = None             # last goals sent by a fast trajectory
        self.lag_scale = None             # factor per joint on the lag time, learned from this run's last push
        self.fast_times = []

    # helpers ------------------------------------------------------------------------------------------------------
    def fast_limits(self):
        s = self.travel_limits()
        if s is None or self.a.dry_run or not self.fast_push:
            return None
        return dict(v=float(s["max_speed_raw_per_s"]), a=float(s["max_accel_raw_per_s2"]), dt=1.0 / max(s["rates_hz"]),
                    v_slow=float(self.client.hello["grasp"]["descend_speed_raw_per_s"]))

    def compute(self, job, r):
        """JOBS[job] in the planning process when there is one. ValueError as plan_slot raises it."""
        t0 = time.monotonic()
        try:
            if self.planner is not None:
                from scripts.hu_plan_worker import WorkerError
                try:
                    return self.planner.compute(job, r)
                except WorkerError as exc:
                    raise gt.Halt(str(exc)) from None
            return JOBS[job](self.model, self.avoid, r)
        finally:
            self.log({"fast_plan_s": round(time.monotonic() - t0, 2), "job": job})

    def here(self):
        """(measured joints, last goals) as lists. After an ordinary move the goals are not known: the joints."""
        raw = [float(self.pos_raw[j]) for j in ARM]
        return raw, (raw if self.goal_sent is None else [float(v) for v in self.goal_sent])

    def send(self, pts, what, slow_from=None):
        """One trajectory through the motor client. FastOff: refused before anything moved."""
        if self.stop_requested:
            raise gt.Halt("stop pressed")
        pts = np.asarray(pts, float)
        kw = {}
        if slow_from is not None:
            kw = dict(slow_from=int(slow_from),
                      contact={"joints": gt.CONTACT_JOINTS, "delta": self.client.hello["grasp"]["contact_lag_delta_raw"]})
        points = [{"q": {j: float(p[i]) for i, j in enumerate(ARM)}} for p in pts]
        r = self.client.call("traj", dt=self._lim["dt"], points=points, label=what.replace(" ", "_")[:40], settle=False,
                             log_dir=str(self.out), **kw)
        if not r.get("ok") and not r.get("stop") and not r.get("contact") and \
                str(r.get("error", "")).startswith("ValueError"):
            raise FastOff(f"server refused: {r['error']}")
        r = self.check(r, what)
        self.goal_sent = pts[-1].copy()
        self.pan_goal, self.pan_lead = int(round(pts[-1][0])), 0     # should an ordinary move follow
        self.check_temps()
        return r

    def stand_still(self, raw=STILL_RAW, reads=1):
        """Wait until the trailing joints have arrived: `reads` times in a row no joint moved more than raw counts
        (at most STILL_S). Before a camera look, and before the sag is read."""
        end, last, still = time.monotonic() + STILL_S, None, 0
        while True:
            r = self.check(self.client.call("positions"), "read positions")
            now = np.array([r["pos"][j] for j in ARM], float)
            still = still + 1 if last is not None and np.abs(now - last).max() <= raw else 0
            if still >= reads or time.monotonic() > end:
                return now
            last = now
            time.sleep(0.06)

    # an ordinary move or glide ends at goals this side does not know (settle corrections, trims)
    def move(self, *a, **kw):
        self.goal_sent = None
        return super().move(*a, **kw)

    def glide(self, *a, **kw):
        self.goal_sent = None
        return super().glide(*a, **kw)

    # one tile -------------------------------------------------------------------------------------------------------
    def push_slot(self, n, k, plan, dry):
        lim = self._lim = self.fast_limits()
        if lim is None:
            return super().push_slot(n, k, plan, dry)
        t0 = time.monotonic()
        if self.on_slot is not None:
            self.on_slot(k)
        physical = set(self.hand) - self.down - set(self.pushed) - set(self.empty)
        standing = physical - {k}
        self.side[k] = hp.free_side(k, standing)
        guess = np.array([hp.slot_xy(k)[0], self.row.y(hp.slot_no(k))]) - (0 if self.shift is None else np.asarray(self.shift))
        roll = plan["roll"]
        if n > 1:
            p = hp.push_points(guess, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"])[0]
            raw, goal = self.here()
            t = self.compute("above", dict(raw=raw, goal=goal, lead=self.lead.tolist(), p=p.tolist(), roll=roll, lim=lim))
            try:
                if "off" in t:
                    raise FastOff(t["off"])
                self.send(t["points"], f"above {k}")
            except FastOff as exc:
                self.log({"fast_off": k, "why": str(exc), "what": "above"})
                self.go_above(p, roll, f"move above {k}", near_ok="last")
        self.stand_still()
        t1 = time.monotonic()
        xy_m, found = self.locate(k, physical)
        t2 = time.monotonic()
        raw, goal = self.here()
        try:
            t = self.compute("lower_push", dict(
                xy=np.asarray(xy_m, float).tolist(), roll=roll, jaw=self.jaw, raw=raw, goal=goal, lim=lim,
                lead=self.lead.tolist(), room=list(hp.room_mm(k, standing, self.row)), toward=getattr(self, "sweep_toward", lambda: None)(),
                lag_scale=None if self.lag_scale is None else [float(v) for v in self.lag_scale],
                lying=list(hp.lying_cols(k, standing, self.hand, self.row))))
        except ValueError as exc:
            raise hp.PlanError(f"after the camera look ({found['how']} at {found['off']:+.1f} mm): {exc}") from exc
        plan = t["plan"]
        self.log({"hu_plan": {kk: plan[kk] for kk in ("roll", "bias_mm", "slack_mm", "contact_mm", "front_mm", "tilt_deg",
                                                      "room", "planned_room", "lying") if kk in plan}, "slot": k,
                  "replanned": t["replanned"]})
        self.snapshot(f"{k}_above")
        if "off" in t:
            return self.slow_after_look(t["off"], k, n, plan, xy_m)
        t3 = time.monotonic()
        self.say(f"Pushing {k} ({n}/{len(self.slots)})")
        try:
            r = self.send(t["lower"], f"lower beside {k}", t["slow_from"])
        except FastOff as exc:
            return self.slow_after_look(exc, k, n, plan, xy_m)
        if r.get("contact"):
            raise gt.Halt(f"{k}: contact while lowering beside the tile ({r.get('reason')}), jaw tips at "
                          f"{self.tip_mm()[2]:.0f} mm. The jaws may be on the tile")
        # the lowering ends while the joints still trail (real elbow: 21 to 39 counts 0.1 s after a fast motion, under 8
        # once settled): only a still arm shows the sag, and the push has no contact check to notice a wrong height
        pos = self.stand_still(raw=1, reads=2)
        self.lead = np.clip(self.goal_sent - pos, -LEAD_MAX_RAW, LEAD_MAX_RAW)
        pts = np.asarray(t["goals"], float)
        # The planned goals start with the lead of the tile before; what was just measured differs by a few counts. The
        # difference fades out over the build up (the goals after that know the sag themselves), or stays when
        # nothing is known about this arm's lag.
        shift = np.clip(self.goal_sent, pos - LEAD_MAX_RAW - 2, pos + LEAD_MAX_RAW + 2) - pts[0]
        fade = np.zeros(len(pts)) if t.get("predicted") else np.ones(len(pts))
        if t.get("predicted"):
            u = np.clip(np.arange(len(pts)) * self._lim["dt"] / t["preload_s"], 0, 1)
            fade = 1 - u * u * (3 - 2 * u)
        moved = pts + shift * fade[:, None]
        if smooth_path.check(moved, self._lim["dt"], self._lim["v"], self._lim["a"])[2]:
            pts = moved
        lo, hi = (np.array([self.client.hello["ranges"][j][x] for j in ARM], float) for x in (0, 1))
        pts = np.clip(pts, lo, hi)
        t4 = time.monotonic()
        try:
            r = self.send(pts, f"push {k}")
        except FastOff as exc:
            raise gt.Halt(f"{k}: {exc} (before the push; the jaws are next to the tile)") from None
        self.pushed.append(k)
        self.log({"hu_pushed": k, "fast": dict(
            lead=[round(v, 1) for v in self.lead], planned_s=t["seconds"], pace=t.get("pace"), predicted=t.get("predicted"), travel_s=round(t1 - t0, 2),
            look_s=round(t2 - t1, 2), plan_s=round(t3 - t2, 2), lower_s=round(t4 - t3, 2),
            push_s=round(time.monotonic() - t4, 2), tile_s=round(time.monotonic() - t0, 2))})
        self.fast_times.append(round(time.monotonic() - t0, 2))
        self.measure_stroke(k, plan, xy_m, r)
        self.snapshot(f"{k}_pushed")
        if n == len(self.slots):
            self.stand_still()           # the way home starts from where the arm really is

    def slow_after_look(self, why, k, n, plan, xy_m):
        """The old contact checked steps for a tile already looked at (nothing has been lowered yet)."""
        self.log({"fast_off": k, "why": str(why), "what": "push"})
        self.say(f"{k}: no fast push ({why}); using the slow steps")
        pm, roll, low = hp.push_points(xy_m, front_mm=plan["front_mm"], bias_mm=plan["bias_mm"]), plan["roll"], hp.PUSH_Z_MM - 2
        self.go_above(pm[0], roll, f"correct above {k}")
        self.push_steps(n, k, pm, roll, low)

    def measure_stroke(self, k, plan, xy_m, r):
        """From the server's own log: how far past the face and how high the jaw tips really went. A short or high
        stroke is told to the operator (no contact check means nothing else would notice)."""
        path = (r.get("summary") or {}).get("log")
        if not path:
            return
        try:
            log = json.loads(Path(path).read_text())
            rows = log["rows"]
            past, at_face, low = stroke_of(self.model, [row[2] for row in rows[::2]], xy_m)
        except (OSError, ValueError, KeyError, IndexError):
            return
        lag = lag_of(self.model.arm)
        if lag is not None:
            try:
                scale = fit_scale(lag, [row[1] for row in rows], [row[2] for row in rows], float(log["dt"]))
                self.lag_scale = scale
                self.log({"lag_scale": dict(slot=k, scale=[round(float(v), 2) for v in scale])})
            except Exception as exc:     # only an improvement for the next push: never a reason to stop
                self.log({"lag_scale_off": f"{type(exc).__name__}: {exc}"})
        self.log({"fast_stroke": dict(slot=k, past_mm=round(past, 1), z_at_face_mm=round(at_face, 1), low_mm=round(low, 1))})
        if low < LOW_MM:
            self.say(f"OPERATOR: check {k}. The jaw tips went down to {low:.0f} mm during the push, close to the "
                     "tiles already lying down")
        if past < SHORT_MM or at_face > HIGH_MM:
            self.say(f"OPERATOR: check {k}. The push ended {past:.0f} mm past the face at {at_face:.0f} mm height, "
                     "so the tile may still stand")
