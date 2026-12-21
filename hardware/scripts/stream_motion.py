"""Streaming motion for arm_server.py: timed trajectories (`traj`) and live targets (`stream`).

Design: docs/STREAMING_MODE_DESIGN.md. Both modes share one safety core that runs every tick:

* the server, not the client, limits speed and acceleration (per-joint second-order limiter),
  so any client input becomes a bounded, smooth motion, never a jump;
* every commanded goal stays inside the reviewed ranges, else stop and hold;
* tracking check: a joint further than track_base + track_per_speed_s * |speed| behind = stop;
* one sync read per tick returns every motor's status byte: any alarm bit = stop;
* one motor's temperature is read every 10th tick (round robin) and reported;
* ticks are scheduled on the monotonic clock; tick_miss_stop late ticks in a row = stop.

Everything is refused unless configs/motion.json streaming.approved is true.

Fast streams (teleoperation): `stream_start` with "fast": true uses streaming.fast (its own speed,
acceleration and servo Goal_Speed / Acceleration registers, set for the stream and restored after it).
Only live streams can be fast; trajectories (the stand-up) always use the ordinary streaming limits.
"""
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, fault_names, read_status
from move_pose import ARM, CONTACT_BASELINE_S, Stop, check_contact

GRIPPER = "gripper"
START_TOL_RAW = 20    # a trajectory must start within this many counts of where the arm is
EPS = 1e-6
END_TICKS = 5         # extra ticks after the end of a trajectory before the reply (settle false)
TEMP_EVERY = 10       # read one motor's temperature every this many ticks
SETTLE_TOL_RAW = 15   # a fast stream returns once every joint is this close to its final goal


def check_streaming(profile):
    """Validate the streaming section. Returns it, or None if absent. Approval is checked by the caller."""
    s = profile.get("streaming")
    if s is None:
        return None
    mj = profile["multi_joint"]

    def num(key, lo, hi, integer=True):
        v = s.get(key)
        ok = type(v) is int if integer else type(v) in (int, float)
        if not ok or not lo <= v <= hi:
            raise ValueError(f"streaming.{key} must be {'an integer' if integer else 'a number'} in {lo}..{hi}")
        return v

    rates = s.get("rates_hz")
    if not isinstance(rates, list) or not rates or any(r not in (30, 50) for r in rates):
        raise ValueError("streaming.rates_hz must be a list of 30 and/or 50")
    servo = mj.get("servo_speed_raw", profile["speed_raw"])
    v = num("max_speed_raw_per_s", 1, 400)
    if v * 1.2 > servo:
        raise ValueError("streaming.max_speed_raw_per_s must stay below multi_joint.servo_speed_raw / 1.2")
    num("max_accel_raw_per_s2", 1, 2000)
    num("track_base_raw", 1, 120)
    num("track_per_speed_s", 0, 1.0, integer=False)
    for j, lim in (s.get("track_limit_overrides_raw") or {}).items():
        if j not in ARM or type(lim) is not int or not 0 < lim <= 150:
            raise ValueError(f"streaming.track_limit_overrides_raw.{j} must be an integer in 1..150")
    num("watchdog_ms", 20, 500)
    num("max_points", 1, 10000)
    num("max_duration_s", 1, 120, integer=False)
    num("tick_miss_stop", 1, 10)
    if type(s.get("approved")) is not bool:
        raise ValueError("streaming.approved must be true or false")
    if s.get("fast") is not None:
        check_fast(s)
    return s


def check_fast(s):
    """Validate streaming.fast (live streams only: teleoperation)."""
    f = s["fast"]
    if not isinstance(f, dict):
        raise ValueError("streaming.fast must be an object")

    def num(key, lo, hi):
        v = f.get(key)
        if type(v) is not int or not lo <= v <= hi:
            raise ValueError(f"streaming.fast.{key} must be an integer in {lo}..{hi}")
        return v

    v = num("max_speed_raw_per_s", s["max_speed_raw_per_s"], 600)
    a = num("max_accel_raw_per_s2", s["max_accel_raw_per_s2"], 3000)
    if num("servo_speed_raw", 1, 1000) < 1.2 * v:
        raise ValueError("streaming.fast.servo_speed_raw must be at least 1.2 x streaming.fast.max_speed_raw_per_s")
    if num("acceleration_raw", 1, 254) * 100 < a:   # the register counts 100 counts/s^2 per unit
        raise ValueError("streaming.fast.acceleration_raw x 100 must be at least streaming.fast.max_accel_raw_per_s2")
    if type(f.get("approved")) is not bool:
        raise ValueError("streaming.fast.approved must be true or false")
    return f


def braking_speed(dist, a, dt):
    """Largest speed from which a tick-by-tick deceleration at a stops within dist."""
    h = a * dt / 2
    return max(0.0, math.sqrt(h * h + 2 * a * dist) - h)


def limit_step(x, v, target, v_ff, v_max, a_max, dt):
    """One tick of the per-joint limiter. Returns the new (goal, speed).

    target moves at v_ff (the trajectory's own speed; 0 for stream targets). The result never
    changes speed by more than a_max * dt and never exceeds v_max, whatever target is.
    """
    e = target - x - v_ff * dt
    v_des = v_ff + math.copysign(min(braking_speed(abs(e), a_max, dt), abs(e) / dt), e)
    v_new = min(max(v_des, v - a_max * dt), v + a_max * dt)
    v_new = min(max(v_new, -v_max), v_max)
    return x + v_new * dt, v_new


class SyncIO:
    """One transaction per tick: sync read (with each motor's status byte) and sync write."""

    def __init__(self, bus, names):
        self.bus, self.names = bus, list(names)
        self.ids = [bus.motors[n].id for n in self.names]

    def read(self):
        rows = self.bus._connected_bus.sync_read_register_with_error(self.ids, "present_position", retries=0)
        out = {}
        for n, (value, status) in zip(self.names, rows, strict=True):
            if status:
                raise Stop(f"{n} reported status 0x{status:02x} ({', '.join(fault_names(status))})")
            out[n] = int(value)
        return out

    def write(self, goals):
        self.bus.sync_write("Goal_Position", {n: int(v) for n, v in goals.items()}, normalize=False)

    def temperature(self, name):
        return read_status(self.bus, name, "Present_Temperature")


class Core:
    """The shared per-tick safety loop state."""

    def __init__(self, motion, dt, start_goal, grip_start=None, limits=None):
        self.m, self.s, self.dt = motion, motion.cfg, dt
        self.v_max, self.a_max = limits or (self.s["max_speed_raw_per_s"], self.s["max_accel_raw_per_s2"])
        self.x = {j: float(start_goal[j]) for j in ARM}
        self.v = {j: 0.0 for j in ARM}
        self.gx = None if grip_start is None else float(grip_start)
        self.ticks, self.misses_in_row, self.misses = 0, 0, 0
        self.late, self.work = [], []
        self.max_lag = {j: 0 for j in ARM}
        self.clamped = {}               # {joint: counts} held back at the end of its reviewed range
        self.temps = {}
        self.rows = []
        self.t0 = self.next_t = motion.clock()
        self.base = None

    def track_limit(self, j):
        s = self.s
        base = (s.get("track_limit_overrides_raw") or {}).get(j, s["track_base_raw"])
        return base + s["track_per_speed_s"] * abs(self.v[j])

    def wait_tick(self):
        clock = self.m.clock
        now = clock()
        if now < self.next_t:
            self.m.sleep(self.next_t - now)
        else:
            late = now - self.next_t
            self.late.append(late)
            if late > self.dt:
                self.misses += 1
                self.misses_in_row += 1
                if self.misses_in_row >= self.s["tick_miss_stop"]:
                    raise Stop(f"{self.misses_in_row} control ticks in a row were late by more than {self.dt * 1000:.0f} ms")
                self.next_t = now  # do not try to catch up with a burst of ticks
            else:
                self.misses_in_row = 0
        self.next_t += self.dt

    def step(self, target, v_ff=None, v_max=None, g_target=None, contact=None, ref=None):
        """Limit, check, write, read, check. Returns the positions read this tick."""
        self.wait_tick()
        t_work = self.m.clock()
        m, arm, dt = self.m, self.m.arm, self.dt
        v_max = v_max or self.v_max
        a_max = self.a_max
        for j in ARM:
            ff = 0.0 if v_ff is None else max(-v_max, min(v_max, v_ff[j]))
            self.x[j], self.v[j] = limit_step(self.x[j], self.v[j], float(target[j]), ff, v_max, a_max, dt)
        goals = {j: int(round(self.x[j])) for j in ARM}
        for j in ARM:
            # 2026-12-17 (operator: "we should just clamp it"): every target was checked against the range, but the
            # limiter can pass one by up to its stopping distance when it started off the path (after a settle
            # correction: right shoulder_lift 829 for a rest at 833, range from 832, stopped a hu on the way home).
            # The goal written is held at the range end. Further out than that is a fault and stops as before.
            lo, hi = arm.ranges[j]
            past = max(lo - goals[j], goals[j] - hi, 0)
            if past > v_max ** 2 / (2 * a_max) + 1:
                raise Stop(f"{j} goal {goals[j]} outside reviewed range [{lo}, {hi}]")
            if past:
                self.clamped[j] = max(self.clamped.get(j, 0), past)
                goals[j] = min(max(goals[j], lo), hi)
        out = dict(goals)
        if g_target is not None and self.gx is not None:
            lo, hi = m.grip.range
            g_target = min(max(float(g_target), lo), hi)
            step = m.grip.speed * dt
            self.gx += max(-step, min(step, g_target - self.gx))
            out[GRIPPER] = int(round(self.gx))
        m.io.write(out)
        arm.goal = goals
        if GRIPPER in out:
            m.grip.goal = out[GRIPPER]
        pos = m.io.read()
        if arm.recorder is not None:
            arm.recorder.add("traj", pos, dict(goals, **{GRIPPER: getattr(m.grip, "goal", None)}))
        for j in ARM:
            lag = pos[j] - goals[j]
            self.max_lag[j] = max(self.max_lag[j], abs(lag))
            if abs(lag) > self.track_limit(j):
                raise Stop(f"{j} is {lag:+d} counts from its goal (limit {self.track_limit(j):.0f} at {abs(self.v[j]):.0f} counts/s)")
        if contact is not None:
            lag = {j: pos[j] - goals[j] for j in contact["joints"]}
            if self.base is None:
                if self.m.clock() - contact["t0"] >= CONTACT_BASELINE_S:
                    self.base = lag
            else:
                check_contact({j: lag[j] - self.base[j] for j in contact["joints"]}, contact["delta"])
        self.ticks += 1
        if self.ticks % TEMP_EVERY == 0:
            names = list(ARM) + ([GRIPPER] if self.gx is not None else [])
            j = names[(self.ticks // TEMP_EVERY) % len(names)]
            self.temps[j] = max(self.temps.get(j, 0), m.io.temperature(j))
        self.work.append(self.m.clock() - t_work)
        self.rows.append([round(self.m.clock() - self.t0, 4), [goals[j] for j in ARM], [pos[j] for j in ARM],
                          None if ref is None else [round(ref[j], 1) for j in ARM], out.get(GRIPPER), pos.get(GRIPPER)])
        return pos

    def at_rest(self):
        return all(abs(self.v[j]) < 1.0 for j in ARM)

    def stop_point(self):
        """Where each joint stops when it decelerates now at a_max (for stream_end and the watchdog)."""
        a = self.a_max
        return {j: self.x[j] + math.copysign(self.v[j] ** 2 / (2 * a), self.v[j]) for j in ARM}

    def summary(self, reason, label, log_dir):
        late = sorted(self.late) or [0.0]
        work = sorted(self.work) or [0.0]
        out = {"reason": reason, "ticks": self.ticks, "duration_s": round(self.m.clock() - self.t0, 3),
               "max_lag": self.max_lag,
               "tick_ms": {"work_mean": round(1000 * sum(work) / len(work), 2),
                           "work_p99": round(1000 * work[min(len(work) - 1, int(0.99 * len(work)))], 2),
                           "late_max": round(1000 * late[-1], 2), "misses": self.misses},
               "temps": self.temps}
        if self.clamped:
            out["clamped"] = self.clamped
        out["log"] = self.m.write_log(label, self.dt, self.rows, out, log_dir)
        return out


class Motion:
    def __init__(self, arm, grip, cfg, grasp, io, reader=None, emit=None, clock=None, sleep=None):
        self.arm, self.grip, self.cfg, self.grasp, self.io = arm, grip, cfg, grasp, io
        self.reader, self.emit = reader, emit
        self.clock = clock or arm.clock
        self.sleep = sleep or arm.sleep

    # ------------------------------------------------------------------ helpers

    def require(self):
        if not self.cfg or self.cfg.get("approved") is not True:
            raise ValueError("streaming motion is not approved (configs/motion.json streaming.approved)")
        if not self.arm.holding:
            raise Stop("streaming motion before enable")

    def dt_of(self, dt):
        for hz in self.cfg["rates_hz"]:
            if abs(float(dt) - 1.0 / hz) < 0.002:
                return 1.0 / hz
        raise ValueError(f"dt {dt} is not one of the approved rates {self.cfg['rates_hz']} Hz")

    def write_log(self, label, dt, rows, summary, log_dir):
        folder = Path(log_dir) if log_dir else ROOT / "diagnostics"
        if not folder.is_dir():
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(label or "motion"))[:40]
        path = folder / f"stream-{safe}-{stamp}.json"
        path.write_text(json.dumps({"label": label, "dt": dt, "columns": ["t", "goal", "pos", "ref", "g_goal", "g_pos"],
                                    "joints": list(ARM), "summary": summary, "rows": rows}) + "\n")
        return str(path)

    def check_point_ranges(self, q, where):
        for j in ARM:
            lo, hi = self.arm.ranges[j]
            if not lo <= q[j] <= hi:
                raise ValueError(f"{where}: {j} {q[j]} outside reviewed range [{lo}, {hi}]")

    # ------------------------------------------------------------- trajectory

    def validate_traj(self, msg):
        """Check the whole trajectory before anything moves. Returns (dt, points, gripper, slow_from, contact)."""
        s = self.cfg
        dt = self.dt_of(msg.get("dt"))
        raw = msg.get("points")
        if not isinstance(raw, list) or len(raw) < 2:
            raise ValueError("points must be a list of at least 2 points")
        if len(raw) > s["max_points"]:
            raise ValueError(f"{len(raw)} points, more than streaming.max_points {s['max_points']}")
        if (len(raw) - 1) * dt > s["max_duration_s"]:
            raise ValueError(f"trajectory lasts {(len(raw) - 1) * dt:.1f} s, more than streaming.max_duration_s")
        pts, grip = [], []
        for k, p in enumerate(raw):
            q = p.get("q") if isinstance(p, dict) else None
            if not isinstance(q, dict) or set(q) < set(ARM):
                raise ValueError(f"point {k}: q must give all five arm joints")
            q = {j: q[j] for j in ARM}
            if not all(type(v) in (int, float) and math.isfinite(v) for v in q.values()):
                raise ValueError(f"point {k}: joint values must be numbers")
            self.check_point_ranges(q, f"point {k}")
            pts.append(q)
            g = p.get("g")
            if g is not None and (type(g) not in (int, float) or not math.isfinite(g)):
                raise ValueError(f"point {k}: g must be a number")
            grip.append(g)
        slow_from = msg.get("slow_from")
        if slow_from is not None and (type(slow_from) is not int or not 1 <= slow_from < len(pts)):
            raise ValueError("slow_from must be a point index after the first point")
        contact = msg.get("contact")
        if contact and slow_from is None:
            raise ValueError("contact checking needs slow_from (it only works at descent speed)")
        if contact and not self.grasp:
            raise ValueError("contact checking needs an approved grasp section for this arm")
        if contact:
            delta = self.grasp["contact_lag_delta_raw"]
            contact = {"joints": [j for j in contact.get("joints", []) if j in ARM],
                       "delta": min(int(contact.get("delta", delta)), delta)}
            if not contact["joints"]:
                raise ValueError("contact needs at least one arm joint")
            if (len(pts) - 1 - slow_from) * dt < CONTACT_BASELINE_S + 0.5:
                raise ValueError(f"the slow segment must last at least {CONTACT_BASELINE_S + 0.5:.1f} s for contact checking")
        if any(g is not None for g in grip):
            if not self.grip.torque_may_be_on:
                raise Stop("gripper goal before enable")
            if slow_from is not None:
                tail = [g for g in grip[slow_from - 1:]]
                last = next((g for g in reversed(grip[:slow_from]) if g is not None), None)
                if any(g is not None and g != last for g in tail):
                    raise ValueError("the gripper may not move in the slow (contact-checked) segment")
        # Speed and acceleration, with the arm at rest before the first and after the last point.
        v_max, a_max = s["max_speed_raw_per_s"], s["max_accel_raw_per_s2"]
        if slow_from is not None and not self.grasp:
            raise ValueError("slow (contact) segments need an approved grasp section for this arm")
        v_slow = min(v_max, self.grasp["descend_speed_raw_per_s"]) if self.grasp else v_max
        seq = [pts[0]] + pts + [pts[-1]]
        for j in ARM:
            for k in range(1, len(seq)):
                v = (seq[k][j] - seq[k - 1][j]) / dt
                lim = v_slow if slow_from is not None and k - 1 >= slow_from else v_max
                if abs(v) > lim * (1 + EPS) + EPS:
                    raise ValueError(f"{j} speed {abs(v):.1f} counts/s into point {k - 1} exceeds {lim}")
                if k >= 2:
                    a = (seq[k][j] - 2 * seq[k - 1][j] + seq[k - 2][j]) / dt ** 2
                    if abs(a) > a_max * (1 + EPS) + 1e-3:
                        raise ValueError(f"{j} acceleration {abs(a):.0f} counts/s^2 at point {k - 2} exceeds {a_max} "
                                         "(send unrounded values; the server rounds)")
        here = self.io.read()
        far = {j: pts[0][j] - here[j] for j in ARM if abs(pts[0][j] - here[j]) > START_TOL_RAW}
        if far:
            raise ValueError("first point is not where the arm is: " + ", ".join(f"{j} {d:+.0f}" for j, d in far.items()))
        return dt, pts, grip, slow_from, contact

    def traj(self, msg, operator):
        self.require()
        dt, pts, grip, slow_from, contact = self.validate_traj(msg)
        use_grip = any(g is not None for g in grip)
        core = Core(self, dt, self.arm.goal, self.grip.position() if use_grip else None)
        v_slow = min(self.cfg["max_speed_raw_per_s"], self.grasp["descend_speed_raw_per_s"]) if self.grasp \
            else self.cfg["max_speed_raw_per_s"]   # without grasp approval slow segments were refused above
        g_now = None
        try:
            for k, q in enumerate(pts):
                slow = slow_from is not None and k >= slow_from
                v_ff = {j: (q[j] - pts[k - 1][j]) / dt for j in ARM} if k else None
                if grip[k] is not None:
                    g_now = grip[k]
                c = None
                if slow and contact:
                    if k == slow_from:
                        contact = dict(contact, t0=self.clock())
                    c = contact
                core.step(q, v_ff=v_ff, v_max=v_slow if slow else None, g_target=g_now, contact=c, ref=q)
                if operator.pressed():
                    raise Stop("stop requested during trajectory")
            end = pts[-1]
            for _ in range(int(1.0 / dt)):  # let the limiter finish (it is exact for a valid trajectory)
                if core.at_rest() and all(abs(core.x[j] - end[j]) < 0.5 for j in ARM):
                    break
                core.step(end, g_target=g_now, ref=end)
                if operator.pressed():
                    raise Stop("stop requested during trajectory")
        except BaseException as exc:
            if use_grip:
                self.grip.hold()
            core.summary(f"stopped: {exc}", msg.get("label"), msg.get("log_dir"))
            raise
        out = {}
        if msg.get("settle"):
            pos = self.arm.settle({j: int(round(end[j])) for j in ARM}, operator)
        else:
            for _ in range(END_TICKS):
                self.sleep(dt)
            pos = self.arm.positions()
        if use_grip:
            gp = self.grip.position()
            out["gripper"] = {"pos": gp, "goal": int(round(core.gx))}
        pos[GRIPPER] = self.grip.position()
        out["summary"] = core.summary("done", msg.get("label"), msg.get("log_dir"))
        return dict(out, pos=pos)

    # ----------------------------------------------------------------- stream

    def parse_target(self, line):
        """A target line -> (q, g). Anything else raises Stop (an unexpected line is a stop request)."""
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            raise Stop("bad JSON during stream")
        if not isinstance(msg, dict):
            raise Stop("unexpected line during stream")
        if msg.get("cmd") == "stream_end" and set(msg) <= {"cmd", "id"}:
            return "end", None
        if "cmd" in msg or "q" not in msg:
            raise Stop(f"stop requested during stream ({msg.get('cmd') or 'not a target'})")
        q = msg["q"]
        if not isinstance(q, dict) or set(q) < set(ARM):
            raise Stop("stream target must give all five arm joints")
        q = {j: q[j] for j in ARM}
        if not all(type(v) in (int, float) and math.isfinite(v) for v in q.values()):
            raise Stop("stream target values must be numbers")
        for j in ARM:
            lo, hi = self.arm.ranges[j]
            if not lo <= q[j] <= hi:
                raise Stop(f"stream target {j} {q[j]} outside reviewed range [{lo}, {hi}]")
        g = msg.get("g")
        if g is not None and (type(g) not in (int, float) or not math.isfinite(g)):
            raise Stop("stream gripper target must be a number")
        return q, g

    def stream(self, msg):
        self.require()
        s = self.cfg
        dt = self.dt_of(msg.get("dt"))
        if not msg.get("fast"):
            return self.run_stream(msg, dt, None)
        f = s.get("fast")
        if not f or f.get("approved") is not True:
            raise ValueError("fast streaming is not approved (configs/motion.json streaming.fast.approved)")
        self.arm.servo_limits(f["servo_speed_raw"], f["acceleration_raw"])
        try:
            out = self.run_stream(msg, dt, (f["max_speed_raw_per_s"], f["max_accel_raw_per_s2"]))
            # The limiter is at rest, but a joint may still be catching up or overshooting: hold the final
            # goal with the fast servo settings until every joint is close to it, so the next ordinary move
            # (which starts from the commanded goal) does not begin with a large lag.
            out["settled"] = self.settle_hold(f["max_speed_raw_per_s"] / f["max_accel_raw_per_s2"] + 1.0)
            out["pos"] = dict(self.arm.positions(), **{GRIPPER: self.grip.position()})
            return out
        except BaseException:
            # Brake while the fast servo Acceleration is still set: restoring the ordinary register
            # (100 counts/s^2) first would let a joint at full fast speed coast for seconds.
            try:
                self.arm.freeze()
                self.sleep(f["max_speed_raw_per_s"] / f["max_accel_raw_per_s2"] + 0.3)
            except Exception:
                pass
            raise
        finally:
            self.arm.servo_limits(*self.arm.normal_servo_limits())

    def settle_hold(self, timeout):
        """Wait (holding the current goal) until every arm joint is within SETTLE_TOL_RAW of it."""
        t_end = self.clock() + timeout
        while True:
            pos = self.arm.positions()
            if all(abs(pos[j] - self.arm.goal[j]) <= SETTLE_TOL_RAW for j in ARM):
                return True
            if self.clock() >= t_end:
                return False
            self.sleep(0.02)

    def run_stream(self, msg, dt, limits):
        s = self.cfg
        limit = min(float(msg.get("max_duration_s", s["max_duration_s"])), float(s["max_duration_s"]))
        use_grip = bool(msg.get("gripper"))
        if use_grip and not self.grip.torque_may_be_on:
            raise Stop("gripper goal before enable")
        core = Core(self, dt, self.arm.goal, self.grip.position() if use_grip else None, limits)
        target = dict(self.arm.goal)
        g_target = core.gx
        last_rx = self.clock()
        ending = None
        self.emit(id=msg.get("id"), ok=True, stream="started", dt=dt, watchdog_ms=s["watchdog_ms"],
                  max_duration_s=limit, v_max=core.v_max, a_max=core.a_max)
        try:
            while True:
                while ending is None and self.reader.ready(0):
                    line = self.reader.readline()
                    if not line:
                        raise Stop("input closed during stream")
                    if not line.strip():
                        continue
                    q, g = self.parse_target(line)
                    if q == "end":
                        ending = "end"
                    else:
                        target, last_rx = q, self.clock()
                        if g is not None and use_grip:
                            g_target = g
                if ending is None and self.clock() - last_rx > s["watchdog_ms"] / 1000:
                    ending = "watchdog"
                if ending is None and self.clock() - core.t0 > limit:
                    ending = "timeout"
                if ending is not None and not isinstance(target, tuple):
                    target = ("stop", core.stop_point())
                goal = target[1] if isinstance(target, tuple) else target
                pos = core.step(goal, g_target=g_target, ref=goal)
                g = {GRIPPER: pos[GRIPPER]} if GRIPPER in pos else {}
                self.emit(state=dict({"t": round(self.clock() - core.t0, 3), "pos": {j: pos[j] for j in ARM},
                                      "goal": dict(self.arm.goal)}, **g))
                if ending is not None and core.at_rest():
                    break
                if ending is not None and self.clock() - core.t0 > limit + 2.0:
                    raise Stop("did not come to rest after the stream ended")
        except BaseException as exc:
            if use_grip:
                self.grip.hold()
            core.summary(f"stopped: {exc}", msg.get("label"), msg.get("log_dir"))
            raise
        # Hold exactly where the limiter stopped.
        hold = {j: min(max(int(round(core.x[j])), self.arm.ranges[j][0]), self.arm.ranges[j][1]) for j in ARM}
        self.arm.command(hold)
        pos = self.arm.positions()
        pos[GRIPPER] = self.grip.position()
        return {"pos": pos, "summary": core.summary(ending, msg.get("label"), msg.get("log_dir"))}
