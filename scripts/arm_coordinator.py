"""Two arm coordination (2026-12-17, dual arm collaboration, MAHJONG_DUAL_ARM_ARCHITECTURE.md sections 5 and 6).

Used by the simulator harness (demos/dual_turn.py) now. Nothing here opens a motor bus or moves anything by itself:
the caller asks before each motion command and reports after it.

1. Zones: boxes in table millimetres. A motion command whose jaw tip path enters a zone needs that zone. An arm gets
   every zone it needs at once or none (no arm holds one zone while it waits for another). A zone is given back when
   the arm's jaw tip is outside it after a command (or during one, through `left_zones`).
2. Timed reservations: each motion command reserves its planned joint poses with the robot time of each pose. Before
   a command starts, its poses are checked against the other arm's reservation at about the same times (within
   WINDOW_S, which covers the tracking lag) and against the other arm's last pose after its command ends. The gap is
   measured between the two arms' collision shapes (hu_push.OtherArm's convex hulls). Too close: the arm waits until
   the other arm's reservation changes. It is refused at once when the other arm cannot make way: it has finished,
   stands parked (idle), or itself waits on a state it has already checked (a deadlock).
3. One clock per arm, in lockstep: an arm may only advance its robot time when no other active arm is behind it, so
   both arms' motions interleave as they would at the same time on the table. An arm that waits for a zone, for the
   other arm's path, or has finished, is idle and holds nobody back.
4. Stop both: a stop, contact or fault on either arm stops the other one too (`stop_all`). It holds where it is.

The lock is a Condition over an RLock: the simulator uses the same lock around every step and every camera frame,
and waiting releases it.

Real arms (clock_fn given, scripts/coordinated_client.py, the dashboard's --two-arm-coordinator): one real clock for
both arms, no lockstep (`advance` is refused). Real arms can lag behind their plan by more than WINDOW_S, so a pose
is checked against the other arm's whole reserved path, not only the poses at about the same time (timed=False).
Stop both must reach a command already sent to the other arm's motor server: `on_stop` callbacks (the dashboard
registers each job's request_stop) run after every first stop. `clear_stop` lets new runs start again once the
operator has seen the stop and no run is active."""
import threading

import numpy as np

CLEAR_MM = 40.0          # least planned gap between the two arms' collision shapes (lag and sag inside the window)
STILL_CLEAR_MM = 15.0    # least gap to an arm that has no command running (as hu_push.OTHER_ARM_CLEAR_MM to a
                         # resting or parked arm): no lag to allow for. 40 mm refused H06 beside the parked right.
WINDOW_S = 0.8           # a pose is compared with the other arm's poses this many seconds before and after it
                         # (simulator speed model only: the real tracking lag is unmeasured until the
                         # MAHJONG_DUAL_ARM_ARCHITECTURE.md 6.4 entry tests, so real mode does not use it)
MAX_POSES = 40           # poses per command used for the check (evenly spaced)
WAIT_LIMIT_S = 120.0     # robot seconds an arm may wait for the other arm's path before it is refused


class Zone:
    def __init__(self, name, x_mm, y_mm, z_mm=(-50.0, 400.0)):
        self.name, self.x, self.y, self.z = name, tuple(x_mm), tuple(y_mm), tuple(z_mm)

    def contains(self, p_mm):
        p = np.asarray(p_mm, float)
        return self.x[0] <= p[0] <= self.x[1] and self.y[0] <= p[1] <= self.y[1] and self.z[0] <= p[2] <= self.z[1]

    @classmethod
    def around(cls, name, xy_mm, half_mm, z_mm=(-50.0, 400.0)):
        x, y = xy_mm
        return cls(name, (x - half_mm, x + half_mm), (y - half_mm, y + half_mm), z_mm)

    def __repr__(self):
        return f"Zone({self.name})"


class Refused(Exception):
    """The command may not run (the other arm blocks for good, or everything was stopped)."""


class Stopped(Refused):
    pass


class Coordinator:
    def __init__(self, models, zones=(), clear_mm=CLEAR_MM, window_s=WINDOW_S, pair=None, still_mm=STILL_CLEAR_MM,
                 clock_fn=None, timed=None, wait_limit_s=WAIT_LIMIT_S):
        """models: {arm: RealArmModel (what the planner knows)}. pair: callable(me, other) -> object with
        gap_mm(q_me, q_other) (default: Clearance from the models). clock_fn: a real clock (time.monotonic) for real
        arms, None for the simulator's lockstep robot time. timed: compare poses only within window_s of each other
        (default: True in the simulator, False with a real clock)."""
        self.cv = threading.Condition(threading.RLock())
        self.models = dict(models)
        self.arms = tuple(self.models)
        self.zones = {z.name: z for z in zones}
        self.owner = {}                                   # zone name -> arm
        self.clock = {a: 0.0 for a in self.arms}
        self.state = {a: "idle" for a in self.arms}       # active | idle | done
        self.res = {a: None for a in self.arms}           # (times, qs) of the command in progress, robot seconds
        self.last_q = {a: None for a in self.arms}
        self.version = 0                                  # bumps whenever a reservation or a zone changes
        self.waiting = {}                                 # arm -> the version it saw when it started waiting in begin
        self.clear_mm, self.window_s = clear_mm, window_s
        self.still_mm = min(still_mm, clear_mm)
        self.stopped = None                               # (arm, reason) once stop_all ran
        self.events = []                                  # what happened, for the run log
        self.min_gap = (float("inf"), None)               # least planned gap that was accepted (mm, time)
        self._pair_factory = pair or (lambda me, other: Clearance(self.models[me], self.models[other]))
        self._pairs = {}
        self.local = threading.local()                    # .arm of the calling thread
        self.clock_fn = clock_fn
        self._t0 = clock_fn() if clock_fn is not None else 0.0
        self.timed = (clock_fn is None) if timed is None else bool(timed)
        self.wait_limit_s = float(wait_limit_s)
        self.on_stop = []                                 # callables(arm, reason), run after the first stop_all

    # clocks --------------------------------------------------------------------------------------------------------
    @property
    def real(self):
        return self.clock_fn is not None

    def now(self, arm=None):
        if self.real:
            return self.clock_fn() - self._t0
        arm = arm or getattr(self.local, "arm", None)
        if arm is None:
            return max(self.clock.values())
        return self.clock[arm]

    def log(self, kind, **kw):
        self.events.append(dict(kind=kind, t=round(self.now(), 2), **kw))

    def activate(self, arm, at=None):
        """The arm takes part in the lockstep again, its clock no earlier than `at` (default: the latest clock)."""
        with self.cv:
            t = max(self.clock.values()) if at is None else at
            self.clock[arm] = max(self.clock[arm], t)
            self.state[arm] = "active"
            self.cv.notify_all()

    def idle(self, arm, done=False):
        with self.cv:
            self.state[arm] = "done" if done else "idle"
            self.cv.notify_all()

    def _stalled(self, o):
        """True when arm o will not move unless someone else acts: finished, parked idle, or waiting in begin on a
        state it has already checked."""
        if self.state[o] == "done":
            return True
        if self.state[o] != "idle":
            return False
        return self.waiting.get(o, self.version) == self.version

    def _why_stalled(self, o):
        return "finished" if self.state[o] == "done" else ("waits for this arm" if o in self.waiting else "stands parked")

    def _my_turn(self, arm):
        t = self.clock[arm]
        for o in self.arms:
            if o != arm and self.state[o] == "active":
                to = self.clock[o]
                if to < t or (to == t and o < arm):
                    return False
        return True

    def advance(self, arm, seconds):
        """Wait (lock released) until no other active arm is behind, then move this arm's clock on."""
        if self.real:
            raise RuntimeError("advance is the simulator's lockstep; real arms run on the real clock")
        with self.cv:
            self.check_stop(arm)
            if self.state[arm] != "active":
                self.activate(arm)
            while not self._my_turn(arm):
                self.cv.wait(timeout=1.0)
                self.check_stop(arm)
            self.clock[arm] += seconds
            self.cv.notify_all()

    def frame_time(self):
        """Robot time every active arm has reached (for video frames)."""
        act = [self.clock[a] for a in self.arms if self.state[a] == "active"]
        return min(act) if act else max(self.clock.values())

    # stop both -----------------------------------------------------------------------------------------------------
    def stop_all(self, arm, reason):
        first = False
        with self.cv:
            if self.stopped is None:
                self.stopped = (arm, reason)
                self.log("stop_all", arm=arm, reason=str(reason)[:200])
                first = True
            self.cv.notify_all()
        if first:
            for fn in list(self.on_stop):     # outside the lock: they talk to motor servers and jobs
                try:
                    fn(arm, reason)
                except Exception as exc:     # one failing callback must not keep the others from stopping
                    self.log("stop_callback_failed", arm=arm, error=f"{type(exc).__name__}: {exc}"[:200])

    def clear_stop(self):
        """Let commands run again after a stop (the caller makes sure no run is active and the operator saw it)."""
        with self.cv:
            if self.stopped is not None:
                self.log("stop_cleared", arm=self.stopped[0])
            self.stopped = None
            self.cv.notify_all()

    def check_stop(self, arm):
        if self.stopped is not None and self.stopped[0] != arm:
            with self.cv:                 # a stopped arm holds: it no longer takes part in the lockstep
                self.state[arm] = "idle"
                self.cv.notify_all()
            raise Stopped(f"the {self.stopped[0]} arm stopped ({self.stopped[1]}); this arm holds where it is")

    # zones -----------------------------------------------------------------------------------------------------------
    def zones_of(self, arm, qs):
        m = self.models[arm]
        out = set()
        for q in qs:
            p = m.tip(np.asarray(q, float)) * 1000
            out |= {n for n, z in self.zones.items() if z.contains(p)}
        return out

    def free_zones(self, arm, q):
        """Give back every zone this arm holds whose box the jaw tip at q is outside of."""
        with self.cv:
            p = self.models[arm].tip(np.asarray(q, float)) * 1000
            gone = [n for n, a in self.owner.items() if a == arm and not self.zones[n].contains(p)]
            for n in gone:
                del self.owner[n]
                self.log("zone_released", arm=arm, zone=n)
            if gone:
                self.version += 1
                self.cv.notify_all()
            return gone

    # reservations --------------------------------------------------------------------------------------------------
    def _pair(self, me, other):
        if (me, other) not in self._pairs:
            self._pairs[(me, other)] = self._pair_factory(me, other)
        return self._pairs[(me, other)]

    def conflict(self, arm, times, qs, res=None, last_q=None):
        """None, or (gap mm, time, what, needed mm) for the first planned pose too near the other arm: clear_mm to
        the other arm's reserved path while its command runs, still_mm to an arm that stands with no command.
        res, last_q: copies of the reservations and poses to judge (default: the present ones)."""
        res = self.res if res is None else res
        last_q = self.last_q if last_q is None else last_q
        for o in self.arms:
            if o == arm or last_q[o] is None:
                continue
            pair = self._pair(arm, o)
            r = res[o]
            idx = np.unique(np.linspace(0, len(qs) - 1, min(len(qs), MAX_POSES)).round().astype(int))
            if not self.timed and hasattr(pair, "first_below"):       # real arms: all poses against all poses
                others, need = (list(r[1]), self.clear_mm) if r is not None else ([last_q[o]], self.still_mm)
                hit = pair.first_below([qs[i] for i in idx], others, need)
                if hit is not None:
                    return hit[0], times[idx[hit[1]]], f"{arm} near the {o} arm", need
                low = getattr(pair, "last_lower_mm", float("inf"))
                if low < self.min_gap[0]:          # a lower bound (bounding spheres) of the accepted gap
                    self.min_gap = (low, round(times[0], 2))
                continue
            for i in idx:
                t, q = times[i], qs[i]
                others = []
                if r is not None and not self.timed:
                    others = r[1]                           # the whole reserved path (thinned in begin)
                elif r is not None:
                    ot, oq = r
                    near = [k for k in range(len(ot)) if abs(ot[k] - t) <= self.window_s]
                    if len(near) > 6:
                        near = [near[int(round(x))] for x in np.linspace(0, len(near) - 1, 6)]
                    others = [oq[k] for k in near]
                    if t > ot[-1] - self.window_s:
                        others.append(oq[-1])
                need = self.clear_mm
                if not others:
                    others, need = [last_q[o]], self.still_mm
                for qo in others:
                    gap = pair.gap_mm(q, qo)
                    if gap < need:
                        return gap, t, f"{arm} near the {o} arm", need
                    if gap < self.min_gap[0]:
                        self.min_gap = (gap, round(t, 2))
        return None

    def begin(self, arm, times, qs, what=""):
        """Before a motion command: wait for its zones and a clear path, then reserve it. times are robot seconds
        from the command's start; qs model joint angles (the first is where the arm is now).

        Real arms: the path check runs without the lock, on a copy of the other arm's reservation, and is done again
        when anything was reserved or given back meanwhile. Real run 20261217-204114: one check held the lock for
        8 s, so the other arm, the website's status and its STOP waited, and the heartbeat stopped the hu."""
        qs = [np.asarray(q, float) for q in qs]
        need = self.zones_of(arm, qs)
        waited_from = None
        with self.cv:
            while True:
                self.check_stop(arm)
                self.local.arm = arm
                if self.real:
                    self.clock[arm] = self.now()
                t0 = self.clock[arm]
                abs_t = [t0 + float(t) for t in times]
                busy = {n for n in need if self.owner.get(n) not in (None, arm)}
                if busy:
                    clash = None
                elif self.real:
                    judged, res, last_q = self.version, dict(self.res), dict(self.last_q)
                    self.cv.release()
                    try:
                        clash = self.conflict(arm, abs_t, qs, res, last_q)
                    finally:
                        self.cv.acquire()
                    if self.version != judged or self.stopped is not None:
                        self.check_stop(arm)
                        if self.version != judged:
                            continue              # the other arm reserved or finished something: judge again
                else:
                    clash = self.conflict(arm, abs_t, qs)
                if not busy and clash is None:
                    break
                if all(self._stalled(o) for o in self.arms if o != arm):
                    # nothing the other arm does can free the way: it finished, stands parked, or itself waits
                    # on what it has already seen (a deadlock). Refuse now instead of waiting for ever.
                    why = f"zone {sorted(busy)} held" if busy else f"{clash[2]}: {clash[0]:.0f} mm (need {clash[3]:.0f})"
                    whom = ", ".join(f"{o} {self._why_stalled(o)}" for o in self.arms if o != arm)
                    self.log("refused", arm=arm, what=what, why=why, other=whom)
                    self.state[arm] = "active"
                    raise Refused(f"{what}: {why}, and the other arm cannot make way ({whom})")
                if waited_from is None:
                    waited_from = t0
                    self.log("wait", arm=arm, what=what, why=sorted(busy) if busy else
                             f"{clash[2]} {clash[0]:.0f} mm at +{clash[1] - t0:.1f} s")
                if self.now() - waited_from > self.wait_limit_s:
                    self.log("refused", arm=arm, what=what, why=f"waited {self.wait_limit_s:.0f} s")
                    self.state[arm] = "active"
                    raise Refused(f"{what}: waited {self.wait_limit_s:.0f} s for the other arm")
                seen = self.version
                self.state[arm] = "idle"
                self.waiting[arm] = seen
                self.cv.notify_all()
                try:
                    while self.version == seen and self.stopped is None and \
                            not all(self._stalled(o) for o in self.arms if o != arm) and \
                            not (self.real and self.now() - waited_from > self.wait_limit_s):
                        self.cv.wait(timeout=0.2 if self.real else 1.0)
                finally:
                    self.waiting.pop(arm, None)
                if not self.real:        # rejoin at the time of the change that woke us
                    self.clock[arm] = max(self.clock[arm], max(self.clock[o] for o in self.arms if o != arm))
                self.state[arm] = "active"
            for n in need:
                if self.owner.get(n) != arm:
                    self.owner[n] = arm
                    self.log("zone_granted", arm=arm, zone=n, what=what)
            if waited_from is not None:
                self.log("resumed", arm=arm, what=what, waited_s=round(self.clock[arm] - waited_from, 2))
            if self.timed:
                self.res[arm] = (abs_t, qs)
            else:                     # every pose is compared with every other one: keep MAX_POSES of them
                keep = np.unique(np.linspace(0, len(qs) - 1, min(len(qs), MAX_POSES)).round().astype(int))
                self.res[arm] = ([abs_t[k] for k in keep], [qs[k] for k in keep])
            self.last_q[arm] = qs[0]
            self.version += 1
            self.state[arm] = "active"
            self.cv.notify_all()

    def end(self, arm, q_now):
        """After a motion command: the reservation shrinks to where the arm is, zones it left are given back."""
        with self.cv:
            self.res[arm] = None
            self.last_q[arm] = np.asarray(q_now, float)
            self.version += 1
            self.free_zones(arm, q_now)
            self.cv.notify_all()

    def hold_pose(self, arm, q_now):
        """Where an arm stands while it has no command (start, staging, after a stop)."""
        with self.cv:
            self.last_q[arm] = np.asarray(q_now, float)
            self.version += 1
            self.cv.notify_all()


class Clearance:
    """Gap between two arms' collision shapes at any pair of poses (hu_push.OtherArm with the other arm movable)."""

    def __init__(self, model, other_model):
        from scripts import hu_push
        self.o = hu_push.OtherArm(model, other_model)

    def gap_mm(self, q_me, q_other):
        o = self.o
        o.d.qpos[o.qadr["other"]] = np.asarray(q_other, float)
        o.mj.mj_kinematics(o.m, o.d)
        o.theirs_world = {g: o._world(g) for g in o.theirs}
        return o.clearance_mm(np.asarray(q_me, float))[0]

    def _spheres(self, qs, which, geoms):
        """Bounding sphere centres (len(qs), len(geoms), 3) mm of one arm's collision shapes at each pose."""
        o = self.o
        out = np.empty((len(qs), len(geoms), 3))
        for i, q in enumerate(qs):
            o.d.qpos[o.qadr[which]] = np.asarray(q, float)
            o.mj.mj_kinematics(o.m, o.d)
            out[i] = o.d.geom_xpos[geoms] * 1000
        return out

    def _shapes(self, q, which, geoms):
        """World hulls [(vertices, radius)] of one arm's collision shapes at pose q."""
        o = self.o
        o.d.qpos[o.qadr[which]] = np.asarray(q, float)
        o.mj.mj_kinematics(o.m, o.d)
        return [o._world(g) for g in geoms]

    def first_below(self, qs_me, qs_other, need_mm):
        """(gap mm, index into qs_me) of the first of my poses that comes within need_mm of any of the other arm's
        poses, else None (2026-12-17: 40 x 40 exact checks took 2.7 s). Bounding spheres first: their gap is
        never more than the true gap, so a pair they keep need_mm apart is clear; only the rest is measured
        exactly with gap_mm."""
        o = self.o
        mine, theirs = list(o.mine), list(o.theirs)
        rm = o.m.geom_rbound[mine] * 1000
        rt = o.m.geom_rbound[theirs] * 1000
        cm = self._spheres(qs_me, "me", mine)                    # (I, Gm, 3)
        ct = self._spheres(qs_other, "other", theirs)            # (J, Gt, 3)
        d = np.linalg.norm(cm[:, None, :, None, :] - ct[None, :, None, :, :], axis=-1)   # (I, J, Gm, Gt)
        lower = (d - rm[None, None, :, None] - rt[None, None, None, :]).min(axis=(2, 3))  # (I, J)
        self.last_lower_mm = float(lower.min()) if lower.size else float("inf")
        from scripts.hu_push import hull_gap
        hulls_me, hulls_other = {}, {}
        for i in range(len(qs_me)):
            for j in np.argsort(lower[i]):
                if lower[i, j] >= need_mm:
                    break
                # Exact, but only for shapes whose spheres come nearer than need_mm, each pose's shapes built once
                # (2026-12-17: the full gap of every pair of poses took 2.3 s, 8 s in the dashboard).
                if i not in hulls_me:
                    hulls_me[i] = self._shapes(qs_me[i], "me", mine)
                if j not in hulls_other:
                    hulls_other[j] = self._shapes(qs_other[j], "other", theirs)
                bound = d[i, j] - rm[:, None] - rt[None, :]
                gap = need_mm
                for k in np.argsort(bound, axis=None):
                    a, b = np.unravel_index(k, bound.shape)
                    if bound[a, b] >= gap:
                        break
                    (va, ra), (vb, rb) = hulls_me[i][a], hulls_other[j][b]
                    gap = min(gap, (hull_gap(va, vb) - ra - rb) * 1000)
                if gap < need_mm:
                    return gap, i
        return None


def smoothstep_poses(q0, q1, seconds, n=None):
    """(times, poses) of a multi_joint move: smoothstep from q0 to q1 over `seconds`."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = n or max(2, min(MAX_POSES, int(np.ceil(seconds / 0.1)) + 1))
    u = np.linspace(0.0, 1.0, n)
    s = u * u * (3 - 2 * u)
    return list(u * seconds), [q0 + (q1 - q0) * x for x in s]
