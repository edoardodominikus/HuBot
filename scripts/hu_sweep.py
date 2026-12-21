"""Fast hu reveal: each arm knocks its tiles over in one continuous zigzag at push height (no stop, picture or
temperature read per tile). Planning and checking only: nothing here opens a port or moves an arm.

User, 2026-12-16: "if possible under 1 minute, we already know our hand position just push it all as long as all of them
drop. we can also allow the left and right arm to be pushing tiles together just dont let them collide".

A sweep is a list of joint poses with a part name. timed() turns it into trajectory points (arm_server traj) within a
speed and acceleration limit: every stretch between two poses speeds up and brakes as hard as allowed, and neighbouring
stretches may overlap (rounded corners) except where a push turns back. Two arms are kept apart by POSITION gates, not by
the clock: an arm enters a stage only when the other has reported the end of the stage before, and every pose of one
arm is checked against every pose of the other inside a stage (stage_gap), so a slow or stopped arm cannot cause a
collision."""
import json
import math
from pathlib import Path

import numpy as np

from scripts import hu_push as hp
from scripts import grasp_tile as gt

ARM = gt.ARM
STREAM_DT = 0.02
MARGIN = 0.97             # of the speed and acceleration limits
GAP_MM = 10.0             # the finger's front edge this far from the face before and after each push (7 until
                          # 2026-12-17: with the real lag and the row 3 mm closer it hit the next tile)
PAST_MM = 24.0            # ... and this far past the face at the end (20 until 2026-12-17, the moving arm ends 2 to
                          # 8 mm short, more at higher speeds). A 30 x 14 mm tile pushed 25 mm up topples at
                          # 25 * tan(25 deg) = 12 mm. hu_push's stroke ends 18 mm + front_mm (about 27 mm) past it.
AWAY_MM = 2.5             # pushes aim this far toward the side already down, away from the next standing tile
OVERLAP = 0.25            # corner rounding: more lets the finger slide sideways before it is back in front
CLEAR_MM = hp.OTHER_ARM_CLEAR_MM + hp.PREVIEW_EXTRA_MM


def counts(model, q):
    return np.asarray(model.zero, float) + np.asarray(model.sign, float) * np.asarray(q, float)[:5] * gt.CPR


def plan_chain(model, order, xy, seed, standing, hand=hp.ALL_HAND_SLOTS, roll=None):
    """[(slot, plan)] in push order, the wrist roll kept close to the one before. xy(slot): where the tile stands (mm)."""
    out, st = [], set(standing)
    for k in order:
        kw = dict(room=hp.room_mm(k, st - {k}), lying=hp.lying_cols(k, st, hand))
        plan = None
        for d in (0.0, 0.1, -0.1, 0.2, -0.2) if roll is not None else ():
            try:
                plan = hp.plan_slot(model, xy(k), seed, rolls=[roll + d], **kw)
                break
            except ValueError:
                pass
        if plan is None:
            try:
                plan = hp.plan_slot(model, xy(k), seed, **kw)
            except ValueError as exc:
                raise ValueError(f"{k}: {exc}") from None
        out.append((k, plan))
        roll = plan["roll"]
        st.discard(k)
    return out


def zigzag(model, plans, xy, gap=GAP_MM, past=PAST_MM, away=AWAY_MM):
    """[(part, q)]: in front of the tile, push, back in front of it, on to the next. All at push height. A shorter piece
    of the stroke plan_slot checked."""
    seq = []
    side = 1.0 if len(plans) < 2 or xy(plans[0][0])[1] > xy(plans[-1][0])[1] else -1.0   # the side that is down
    for k, p in plans:
        pts = hp.push_points(xy(k), front_mm=p["front_mm"], bias_mm=p["bias_mm"] + side * away)
        d, face = hp.PUSH_DIR, (pts[2][:2] - hp.PUSH_DIR * hp.PUSH_PAST_MM)
        at = lambda along: np.r_[face + d * (along - p["front_mm"]), hp.PUSH_Z_MM]
        front = hp._ik_near(model, at(-gap), p["roll"], p["q"][1])
        push = hp._ik_near(model, at(past), p["roll"], front)
        seq += [(f"front {k}", front), (f"push {k}", push), (f"back {k}", front)]
    return seq


def timed(model, seq, v, a, overlap=OVERLAP, dt=STREAM_DT):
    """(points (n, 5) raw counts, part index per point, seconds). overlap: share of the shorter neighbour's half that two
    stretches may share, 0 after a push (the stroke must be complete before the jaws turn back)."""
    w = [counts(model, q) for _, q in seq]
    v, a = v * MARGIN, a * MARGIN
    legs = []
    for i in range(len(w) - 1):
        d = np.abs(w[i + 1] - w[i]).max()
        if d < 0.5:
            continue
        full = d >= v * v / a
        legs.append(dict(i=i, d=w[i + 1] - w[i], T=d / v + v / a if full else 2 * math.sqrt(d / a),
                         r=(v / a) if full else math.sqrt(d / a)))

    def lay(shares):
        t, starts = 0.0, []
        for n, g in enumerate(legs):
            if n:
                prev = legs[n - 1]
                t -= shares[n] * min(prev["r"], g["r"])
            starts.append(t)
            t += g["T"]
        return starts, t

    def sample(shares):
        starts, total = lay(shares)
        t = np.arange(int(math.ceil(total / dt)) + 1) * dt
        x = np.repeat(w[0][None], len(t), 0)
        part = np.zeros(len(t), int)
        for g, t0 in zip(legs, starts):
            u = np.clip(t - t0, 0, g["T"])
            r, T = g["r"], g["T"]
            peak = 1.0 / (T - r)
            s = np.where(u < r, 0.5 * peak * u * u / r,
                         np.where(u <= T - r, peak * (u - r / 2), 1 - 0.5 * peak * (T - u) ** 2 / r))
            x += s[:, None] * g["d"]
            part[t >= t0] = g["i"]
        return x, part, total

    turn = [0.0] + [0.0 if seq[g["i"]][0].startswith("push") else overlap for g in legs[1:]]
    shares = list(turn)
    for _ in range(60):      # shrink only the corners that break a limit
        x, part, total = sample(shares)
        z = np.vstack([x[:1], x, x[-1:]])
        vel, acc = np.abs(np.diff(z, axis=0)).max(1) / dt, np.abs(np.diff(z, 2, axis=0)).max(1) / dt ** 2
        bad = set(part[np.clip(np.where(vel > v / MARGIN)[0], 0, len(part) - 1)]) | set(
            part[np.clip(np.where(acc > a / MARGIN)[0], 0, len(part) - 1)])
        if not bad:
            return x, part, (len(x) - 1) * dt
        hit = False
        for n, g in enumerate(legs):
            if any(legs[m]["i"] in bad for m in range(max(0, n - 1), min(len(legs), n + 2))) and shares[n] > 0:
                shares[n] = 0.0 if shares[n] < 0.05 else shares[n] * 0.7
                hit = True
        if not hit:
            break
    raise ValueError("could not time the sweep within the speed and acceleration limits")


class Pair:
    """Least gap between the two arms for any pair of poses (both move, unlike hu_push.OtherArm)."""

    def __init__(self, left, right):
        self.o = hp.OtherArm(left, right)

    def gap(self, q_left, q_right):
        o = self.o
        o.d.qpos[o.qadr["other"]] = q_right
        o.mj.mj_kinematics(o.m, o.d)
        o.theirs_world = {g: o._world(g) for g in o.theirs}
        return o.clearance_mm(np.asarray(q_left, float))

    def stage_gap(self, lefts, rights, stop_below=None):
        """(least gap mm, which parts) over EVERY pair of poses."""
        best = (100.0, "")
        for qr in rights:
            o = self.o
            o.d.qpos[o.qadr["other"]] = qr
            o.mj.mj_kinematics(o.m, o.d)
            o.theirs_world = {g: o._world(g) for g in o.theirs}
            for ql in lefts:
                g = o.clearance_mm(np.asarray(ql, float))
                if g[0] < best[0]:
                    best = g
                    if stop_below is not None and best[0] < stop_below:
                        return best
        return best


def poses_of(model, pts, every_s=0.25, dt=STREAM_DT):
    step = max(1, int(round(every_s / dt)))
    idx = sorted(set(range(0, len(pts), step)) | {len(pts) - 1})
    return [model.q({j: pts[k][i] for i, j in enumerate(ARM)}) for k in idx]


# Sag: a moving arm's servos stay a steady few counts off their goals (elbow 11 to 18, at H01 25), for each tile about
# the same every run. Measured in an air sweep (scripts/hu_sweep_log.py RUN --save), taken off every goal.
SAG_FILE = Path(__file__).resolve().parents[1] / "configs/hu_sweep_sag.json"
SAG_MAX_RAW = 40


def load_sag(arm="left"):
    """{slot: counts (ARM order)} measured for this arm under its present calibration, else {}."""
    from scripts.default_pose import calibration_key
    try:
        rec = json.loads(SAG_FILE.read_text())
    except (OSError, ValueError):
        return {}
    if rec.get("arm") != arm or rec.get("calibration") != calibration_key(arm):
        return {}
    return {k: np.clip(np.array(v, float), -SAG_MAX_RAW, SAG_MAX_RAW) for k, v in rec["sag_raw"].items()}


def trimmed(model, seq, sag):
    """seq with each tile's measured sag taken off its goals, so the arm itself runs where seq says."""
    out = []
    for name, q in seq:
        off = sag.get(name.split()[-1])
        if off is not None:
            q = model.q(dict(zip(ARM, counts(model, q) - off)))
            model.raw(q)                       # inside the reviewed ranges
        out.append((name, q))
    return out


# Air sweep: the same zigzag high above the tiles ----------------------------------------------------------------
RAISE = np.array([0.0, -400.0, -50.0, 0.0, 0.0])      # raw counts added to every pose of the push (ARM order);
                          # chosen so the right arm can stay at its default position of 2026-12-16 (38 mm clear)
AIR_FLOOR_MM = 85.0       # every commanded sample stays this high. Tiles are 30 mm high; the left tip ran up to 37 mm
                          # below its goal during fast moves
PART_S = 50.0             # one trajectory at most this long (the server allows 60 s)
ORDER = tuple(f"H{i:02}" for i in range(17, 0, -1))
START_MOVED_RAW = 25      # the arm may move this much between planning and torque on
TOPPLE_MM = 12.0          # finger travel past the face at which a tile topples


def air_rows(model, plans, xy, sag=None):
    """zigzag() with the shoulder and elbow raised by RAISE: the same joint movements as the real push, far above the
    tiles. (The same table positions 100 mm up are out of reach: the left base stands beside H15.)"""
    out = []
    for name, q in trimmed(model, zigzag(model, plans, xy), sag or {}):
        up = model.q(dict(zip(ARM, counts(model, q) + RAISE)))
        model.raw(up)                          # inside the reviewed ranges
        out.append((name, up))
    return out


def split(model, seq, v, a, limit_s=PART_S):
    """The sequence as trajectories of at most limit_s, each starting and ending at rest in front of a tile."""
    parts, start = [], 0
    while start < len(seq) - 1:
        stops = [i for i in range(start + 1, len(seq)) if i == len(seq) - 1 or seq[i][0].startswith("back")]
        best = None
        for i in stops:
            pts, part, T = timed(model, seq[start:i + 1], v, a)
            if T > limit_s:
                break
            best = (i, pts, part, T)
        if best is None:
            raise ValueError("one stretch of the sweep is longer than a trajectory may last")
        parts.append((seq[start][0], best[1], [seq[start + p][0] for p in best[2]], best[3]))
        start = best[0]
    return parts


class AirSweep(gt.Grasp):
    """Left arm only: the joint movements of the hu zigzag, raised far above the tiles (RAISE), no tile is touched. Measures how well the arm follows at
    the streaming limits in motion.json. The other arm is read first (torque off) and must be clear of every pose."""

    sag = {}                  # load_sag(): taken off the goals, and added back to judge the strokes

    def __init__(self, args, model, view, feeds):
        from datetime import datetime
        args.selected = None
        args.place_mm = None
        super().__init__(args, model, view, feeds)
        if self.arm != "left":
            raise ValueError("The sweep is planned for the left arm only")
        old = self.out
        self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-hu-air-{self.arm}"
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
        self.mode, self.completed, self.avoid, self.result = "hu-air", False, None, None
        self.other_model = args.other_model
        self.sag = load_sag(self.arm)
        self.read_other = args.read_other          # () -> raw joints of the other arm, torque off

    def plan_outside(self, job):
        """plan_air() in its own process: the dashboard's cameras and YOLO slow planning inside it about 15 times."""
        import json
        import subprocess
        import sys
        import time
        from pathlib import Path
        job.update(sag={k: v.tolist() for k, v in self.sag.items()}, arm=self.arm, other_arm=self.other_model.arm, base=np.asarray(self.model.base, float).tolist(),
                   other_base=np.asarray(self.other_model.base, float).tolist())
        (self.out / "plan_job.json").write_text(json.dumps(job) + "\n")
        with open(self.out / "plan.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-m", "scripts.hu_sweep", str(self.out)], stdout=log, stderr=log,
                                 cwd=Path(__file__).resolve().parents[1])
            t0 = time.monotonic()
            while p.poll() is None:
                time.sleep(0.1)
                if self.stop_requested or time.monotonic() - t0 > 180:
                    p.kill()
                    p.wait()
                    raise gt.Halt("stop pressed" if self.stop_requested else "planning took longer than 3 minutes")
        try:
            out = json.loads((self.out / "plan.json").read_text())
        except (OSError, ValueError):
            raise gt.Halt(f"planning failed, see {self.out / 'plan.log'}") from None
        if "error" in out:
            raise ValueError(out["error"])
        return np.array(out["first"]), [(n, np.array(x), names, T) for n, x, names, T in out["parts"]], out["lowest"]

    def plan_air(self, q_rest, q_ht, v, a):
        xy = lambda k: np.asarray(hp.slot_xy(k), float)
        plans = plan_chain(self.model, ORDER, xy, q_ht, hp.ALL_HAND_SLOTS)
        rows = air_rows(self.model, plans, xy, self.sag)
        self.check_path(q_rest, q_ht)
        self.check_path(q_ht, rows[0][1])
        self.check_path(rows[-1][1], q_ht)
        parts = split(self.model, rows, v, a)
        self.lowest = 1e9
        for _, pts, _, _ in parts:
            for q in poses_of(self.model, pts, 0.1):
                tip = float(self.model.tip(q)[2] * 1000)
                self.lowest = min(self.lowest, tip)
                if tip < AIR_FLOOR_MM or self.model.lowest_link(q) * 1000 < gt.MIN_LINK_PATH_MM:
                    raise gt.Halt(f"the air sweep would pass {tip:.0f} mm above the table")
        self.avoid.check_path(q_rest, q_ht, "to hover_test")
        self.avoid.check_path(q_ht, rows[0][1], "to the row")
        for name, q in rows:                   # a stop can happen at any tile: the way home from each is clear
            self.check_path(q, q_ht)
            self.avoid.check_path(q, q_ht, f"home from {name}")
        self.avoid.check([q for _, pts, _, _ in parts for q in poses_of(self.model, pts, 0.25)], "air sweep")
        return rows, parts

    def sequence(self):
        self.say(f"Reading the {self.other_model.arm} arm (torque off) to keep clear of it")
        try:
            other = self.read_other()
        except RuntimeError as exc:
            raise gt.Halt(f"the {self.other_model.arm} arm could not be read: {exc}") from None
        self.other_raw = other
        self.client = self.motor_client()
        hello = self.client.hello
        if not hello.get("ok"):
            raise gt.Halt(f"motor server refused: {hello}")
        s = hello.get("streaming")
        if not s:
            raise gt.Halt("trajectories are not approved for this arm (streaming in motion.json)")
        v, a = s["max_speed_raw_per_s"], s["max_accel_raw_per_s2"]
        start = {j: int(hello["pos"][j]) for j in ARM}
        self.q = q_rest = self.model.q(start)
        hover = self.poses["hover_test"]["raw"]
        self.say("Planning the air sweep, torque is still off")
        try:
            first, parts, self.lowest = self.plan_outside(dict(start=start, hover=hover, v=v, a=a, other=other))
        except ValueError as exc:
            raise gt.Halt(str(exc)) from exc
        total = sum(p[3] for p in parts)
        self.log({"air_sweep": dict(v=v, a=a, seconds=round(total, 1), parts=len(parts), raise_raw=RAISE.tolist(), lowest_mm=self.lowest, other_raw=other, sag_raw={k: v.tolist() for k, v in self.sag.items()})})
        self.gate(f"AIR SWEEP, LEFT arm, at least {self.lowest:.0f} mm above the table at {v} counts/s and {a} counts/s², about "
                  f"{total:.0f} s over the row. No tile is touched. Keep hands clear. Press c to switch torque on.")
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in ARM}
        # 2026-12-16 23:25: with torque off the raised arm sank during the 8 s of planning (lift 544, elbow 1081 counts)
        # and the first move then started from a pose nobody had checked
        moved = {j: r["pos"][j] - start[j] for j in ARM if abs(r["pos"][j] - start[j]) > START_MOVED_RAW}
        if moved:
            self.release()                     # it lay here with torque off a moment ago
            raise gt.Halt("the arm moved while the sweep was planned (" + ", ".join(f"{j} {d:+d}" for j, d in moved.items())
                          + " counts), torque is off again. Put it where it stays by itself and start again")
        lo = hello["ranges"]["gripper"][0]
        if r["pos"].get("gripper", lo) > lo + 30:
            self.gripper(lo, "close the jaws")
        if getattr(self, "avoid", None) is None:
            self.avoid = hp.OtherArm(self.model, self.other_model, self.other_raw)
        above = self.model.raw(first)

        def plain():
            self.say("Moving to hover_test")
            self.move(hover, "move to hover_test", settle=False)
            return self.move(above, "move above the row")
        self.extended = True
        if self.travel_limits() is not None:
            self.say("Moving above the row in one motion")
        floor = gt.MIN_TIP_PATH_MM / 1000          # both legs were checked to this (plan_air)
        self.travel([(hover, floor, None), (above, floor, None)], "move above the row", plain)
        results = []
        for n, (name, pts, names, T) in enumerate(parts, 1):
            if self.stop_requested:
                raise gt.Halt("stop pressed")
            self.say(f"Air sweep part {n}/{len(parts)}, {T:.0f} s")
            here = self.check(self.client.call("positions"), "read positions")["pos"]
            lead = np.array([here[j] for j in ARM], float) - pts[0]     # start where the arm is, fade to the plan
            if np.abs(lead).max() > 25:
                raise gt.Halt(f"the arm is {np.abs(lead).max():.0f} counts from where the sweep starts")
            send = self._from_here(pts, lead, v, a)
            r = self.check(self.client.call("traj", dt=STREAM_DT, points=[dict(q=dict(zip(ARM, map(float, p)))) for p in send],
                                            label=f"air_sweep_{n}", settle=True, log_dir=str(self.out)), f"air sweep part {n}")
            # settle: stretched out at H05 the lift rested 34 counts under its goal (2026-12-17), further than a
            # trajectory may start from its plan. The server then corrects the goal until the arm is there.
            self.q = self.model.q(r["pos"])
            results.append((r.get("summary") or {}, names))
            self.check_temps()
        self.result = self.report(results, s)
        self.log({"air_result": self.result})
        self.completed = True
        self.go_home("air sweep complete")
        self.say(self.result["text"])

    def go_home(self, why=""):
        """Home from where the arm really is (a stop leaves it anywhere on the way), checked from there."""
        r = self.check(self.client.call("positions"), "read positions")     # sets self.q
        q_ht = self.model.q(self.poses["hover_test"]["raw"])
        self.check_path(self.q, q_ht)
        if self.avoid is None:
            self.avoid = hp.OtherArm(self.model, self.other_model, self.other_raw)
        try:
            self.avoid.check_path(self.q, q_ht, "home")
        except ValueError as exc:
            raise gt.Halt(str(exc)) from exc
        if getattr(self, "completed", False) and not getattr(self, "home_refused", False):
            self.home_in_one_motion(why)
        else:
            super().go_home(why)          # after a stop: the plain moves

    def home_in_one_motion(self, why):
        """Normal end, jaws closed and high: hover_test and rest as one trajectory (travel), else the plain way."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        hover = self.poses["hover_test"]["raw"]
        lo = self.client.hello["ranges"]["gripper"][0]

        def plain():
            try:
                self.gripper(lo, "close gripper")
            except gt.Halt:
                pass
            self.move(hover, "move to hover_test")
            return self.move(self.rest, "move to rest")
        try:                                   # plan_air checked this way from the start pose, rest is where torque came on
            self.check_path(self.model.q(hover), self.model.q(self.rest))
            self.avoid.check_path(self.model.q(hover), self.model.q(self.rest), "home")
        except (ValueError, gt.Halt) as exc:   # the arm holds here, the operator decides: h is the plain way as before
            self.home_refused = True
            raise gt.Halt(f"the way home: {exc}") from exc
        floor = gt.MIN_TIP_PATH_MM / 1000
        self.travel([(hover, floor, None), (self.rest, floor, 0)], "return to rest", plain, gripper=lo)
        self.extended = False
        self.release()

    @staticmethod
    def _from_here(pts, lead, v, a):
        """pts shifted to start at the measured position, the shift fading out slowly within the limits."""
        if np.abs(lead).max() < 0.5:
            return np.vstack([pts[:1] + lead, pts])
        T = max(1.0, 2 * np.abs(lead).max() / (0.3 * v), math.sqrt(6 * np.abs(lead).max() / (0.3 * a)))
        # whole steps, so the fade ends exactly on the plan (2026-12-16 23:27: it ended a part step early and the
        # motor server refused the jump, 107 of 100 counts/s^2; nothing had moved)
        n = int(math.ceil(T / STREAM_DT))
        u = np.arange(n + 1) / n
        fade = pts[:1] + (1 - u * u * (3 - 2 * u))[:, None] * lead
        return np.vstack([fade, pts[1:]])

    def report(self, results, s):
        """How well the arm followed: largest lag against the stop limit, lowest tip, and the shortest real stroke."""
        from scripts.hu_sweep_log import follow
        return follow(self.model, results, s, self.sag)


def _plan_job(folder):
    """Planner process of AirSweep.plan_outside: arm models only, no motors."""
    import json
    from pathlib import Path
    from scripts.real_arm_model import RealArmModel
    job = json.loads((Path(folder) / "plan_job.json").read_text())
    air = AirSweep.__new__(AirSweep)           # only its checks are used
    air.model, other = RealArmModel(arm=job["arm"]), RealArmModel(arm=job["other_arm"])
    air.model.base, other.base = np.array(job["base"]), np.array(job["other_base"])
    air.avoid = hp.OtherArm(air.model, other, job["other"])
    air.sag = {k: np.array(v) for k, v in job.get("sag", {}).items()}
    try:
        rows, parts = air.plan_air(air.model.q(job["start"]), air.model.q(job["hover"]), job["v"], job["a"])
        out = dict(first=np.asarray(rows[0][1]).tolist(), lowest=air.lowest,
                   parts=[(n, x.tolist(), names, float(T)) for n, x, names, T in parts])
    except (ValueError, gt.Halt) as exc:
        out = dict(error=str(exc))
    (Path(folder) / "plan.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    import sys
    _plan_job(sys.argv[1])
