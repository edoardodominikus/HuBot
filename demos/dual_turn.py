"""Dual arm collaboration in one turn (2026-12-17), simulation only (nothing real is opened).

The right arm draws W02 (upper) from the wall onto the shared buffer B (-64, 54). The left arm takes it from B to T (where the flip
starts). Both use the real pick and place code (grasp_tile.Grasp) at the saved speeds (200/600, cap 360), with the
arm following like the real one (demos/speed_model.py).

  sequential  the right arm draws and goes back to rest, then the left arm starts from rest (today).
  parallel    while the right arm picks, the left arm moves to a staging pose outside the buffer. When the right arm
              has let go and its jaw tip is DEPART_MM away from B (the overhead camera sees the tile again), the
              left arm's pick starts while the right arm still returns.
  stop        parallel, then a fault on the right arm during its return: both arms must stop and hold.

Both arms run in their own threads on one simulator with one clock per arm in lockstep (scripts/arm_coordinator.py):
zones (BUFFER), timed path reservations checked between the two arms' collision shapes, and stop both.

    MUJOCO_GL=egl python -m demos.dual_turn MODE [--seed N] [--video]

Writes outputs/connected_sim/dual_turn/<mode>_s<seed>/result.json (and a video with --video)."""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from demos import speed_model as sm
from demos.speed_max import tiles_for
from scripts import arm_coordinator as ac
from scripts import connected_sim as cs

LEVEL = "s200"
FLIP_YAW_TOL_DEG = 12.0      # scripts/flip_tile.YAW_TOL_DEG: the long side within this of +X is flipped where it lies
BUFFER_XY = (20.0, -40.0)  # the shared buffer, in the open middle of the table. Tried before: the printed B cell at
                           # (-68, -40) is 36 mm from the standing H06 and H07 (the left jaw touched H06 there), and
                           # (-64, 54) put the right carry 36 mm from the left arm at rest (job 532 waited for ever).
                           # Here: 124 mm from the nearest tile, 84 mm (right) and 100 mm (left) from the other arm at
                           # rest or staged (scratchpad buffer_scan.py), fingers within 35 deg for both arms.
DEPART_MM = 110.0        # the right jaw tip this far from B (in the plane) before the left arm looks and moves in
BUFFER_HALF_MM = 60.0
GAP_EVERY_S = 0.1


class ParallelSim(cs.ConnectedSim):
    """ConnectedSim with one clock per arm (lockstep through the coordinator) and one lock around every step."""

    def __init__(self, tiles, co, **kw):
        self.co = co
        self._clock0 = 0.0
        self.on_step = None
        self.inject = None                 # (arm, robot time) of a fault, for the stop test
        self.true_gap = [float("inf"), None]
        self.both_moving = False                 # set by the demo while both arms work (not one of them parked)
        self.gap_both = [float("inf"), None]     # the closest true gap in that time
        self._next_gap = 0.0
        self.truth_pair = None
        super().__init__(tiles, **kw)

    @property
    def clock(self):
        co = self.__dict__.get("co")
        if co is None:
            return self.__dict__.get("_clock0", 0.0)
        return co.now()

    @clock.setter
    def clock(self, v):
        self._clock0 = v

    def advance(self, seconds):
        co = self.co
        arm = getattr(co.local, "arm", None)
        if arm is None:
            return
        try:
            co.advance(arm, seconds)
        except ac.Stopped as exc:
            raise cs.SimStop(str(exc)) from None
        with co.cv:
            self.apply()               # the other arm may have moved while this one waited
            co.free_zones(arm, self.belief[arm].q(self.raw[arm]))     # a zone is given back as the tip leaves it
            if self.inject and arm == self.inject[0] and co.clock[arm] >= self.inject[1]:
                self.inject = None
                co.stop_all(arm, "injected fault (stop test)")
                raise cs.SimStop("injected fault (stop test)")
            if co.clock[arm] >= self._next_gap and len(self.arms) == 2:
                self._next_gap = co.clock[arm] + GAP_EVERY_S
                if self.truth_pair is None:
                    self.truth_pair = ac.Clearance(self.truth["left"], self.truth["right"])
                g = self.truth_pair.gap_mm(self.truth["left"].q(self.raw["left"]), self.truth["right"].q(self.raw["right"]))
                if g < self.true_gap[0]:
                    self.true_gap = [g, round(co.clock[arm], 2)]
                if self.both_moving and g < self.gap_both[0]:
                    self.gap_both = [g, round(co.clock[arm], 2)]
            if self.on_step is not None:
                self.on_step(arm)
            while self.video_dt < 1e8 and self._next_frame <= co.frame_time():
                self.frames.append(self.video_frame())
                self._next_frame += self.video_dt


class LockedFeed(cs.SimFeed):
    def get(self):
        with self.sim.co.cv:
            return super().get()


class CoordArm(sm.SpeedArm):
    """The simulated motor server, asking the coordinator before every motion command."""

    def call(self, cmd, **kw):
        co, sim, arm = self.sim.co, self.sim, self.arm
        co.local.arm = arm
        model = sim.belief[arm]
        if cmd in ("move", "traj"):
            try:
                times, qs = self.plan_of(cmd, kw)
                co.begin(arm, times, qs, what=kw.get("label") or cmd)
            except ac.Stopped as exc:
                r = dict(ok=False, stop=True, reason=str(exc), pos=dict(sim.raw[arm]))
                self.log({"call": dict(cmd=cmd), "reply": r, "sim_clock": round(sim.clock, 2)})
                return r
            except ac.Refused as exc:
                r = dict(ok=False, error=f"coordinator: {exc}", pos=dict(sim.raw[arm]))
                self.log({"call": dict(cmd=cmd), "reply": r, "sim_clock": round(sim.clock, 2)})
                return r
        with co.cv:
            r = super().call(cmd, **kw)
        if cmd in ("move", "traj"):
            co.end(arm, model.q(sim.raw[arm]))
        if r.get("stop"):
            co.stop_all(arm, r.get("reason"))
        return r

    def plan_of(self, cmd, kw):
        model = self.sim.belief[self.arm]
        now = model.q(self.sim.raw[self.arm])
        if cmd == "move":
            mj = self.cfg["multi_joint"]
            v = min(float(kw.get("speed") or mj["max_speed_raw_per_s"]), mj["max_speed_raw_per_s"])
            goal = {j: kw["goal"][j] for j in cs.ARM}
            dist = max(abs(goal[j] - self.sim.raw[self.arm][j]) for j in cs.ARM)
            return ac.smoothstep_poses(now, model.q(goal), 1.5 * dist / v + 0.3)
        pts = kw["points"]
        dt = float(kw["dt"])
        return [k * dt for k in range(len(pts))], [now] + [model.q(p["q"]) for p in pts[1:]]


def make_grasp(sim, arm, row, place_xy, keys, rest_raw=None, place_yaw_deg=None):
    import scripts.grasp_tile as gt

    class Grasp(gt.Grasp):       # the same class name, so the fast (one motion) path stays on
        @property
        def rest(self):
            return self._rest_fixed if self._rest_fixed is not None else self._rest

        @rest.setter
        def rest(self, v):
            self._rest = v

    from types import SimpleNamespace
    args = SimpleNamespace(dry_run=False, grasp=True, open_raw={"left": 2500, "right": 2300}[arm],
                           tile_width=gt.TILE_SHORT_MM, grip_torque=15.0, grip_squeeze=15, auto=True,
                           selected=row, arm=arm, place_mm=list(place_xy), place_yaw_deg=place_yaw_deg, release_extra_mm=None)
    job = Grasp(args, sim.belief[arm], None, (LockedFeed(sim, "overhead"), LockedFeed(sim, arm)))
    job._rest_fixed = None if rest_raw is None else {j: int(rest_raw[j]) for j in cs.ARM}
    job.out = job.out.with_name(job.out.name + f"-{arm}")     # two runs may start in the same second
    job.out.mkdir(parents=True, exist_ok=True)
    for k in keys:
        job.keys.put(k)
    return job


def statuses(job):
    return [e["status"] for e in job.events if "status" in e]


def run(mode, seed, video, out, buffer_yaw_deg=None, left_place_yaw_deg=None):
    import scripts.grasp_tile as gt
    from demos.connected_flip import click_free
    from demos.connected_slice import click_target

    tiles = tiles_for("draw_right", seed)
    probe = cs.ConnectedSim.__new__(cs.ConnectedSim)     # the belief models before the simulator exists
    models = {a: cs.ConnectedSim.belief_model(probe_init(probe), a) for a in ("left", "right")}
    B, T = np.array(BUFFER_XY, float), np.array(cs.CELLS["T"]["xy"], float)
    co = ac.Coordinator(models, zones=[ac.Zone.around("BUFFER", B, BUFFER_HALF_MM)])
    sim = ParallelSim(tiles, co, out=out, video_dt=0.5 if video else 1e9)
    sm.install(sim, LEVEL)
    cs.SimArmClient = CoordArm
    cs.set_active(sim)
    for a in ("left", "right"):
        co.hold_pose(a, sim.belief[a].q(sim.raw[a]))
    left_rest = dict(sim.raw["left"])
    keys = ("c", "r", "r")
    t_wall = time.time()

    with co.cv:
        row_r = click_target(sim, "W02", "upper")
    right = make_grasp(sim, "right", row_r, B, keys, place_yaw_deg=buffer_yaw_deg)
    state = dict(triggered=None, left=None, staged=None, stop_at=None, left_q_at_stop=None)

    def trigger(arm):
        if arm != "right" or state["triggered"] is not None or mode == "sequential":
            return
        placed = any("placed" in e for e in right.events)
        tip = sim.truth["right"].tip(sim.truth["right"].q(sim.raw["right"])) * 1000
        if placed and np.linalg.norm(tip[:2] - B) >= DEPART_MM:
            state["triggered"] = round(co.clock["right"], 2)
            co.log("left_go", why=f"right let go and is {np.linalg.norm(tip[:2] - B):.0f} mm from B")
            co.activate("left", at=co.clock["right"])
            if mode == "stop":
                sim.inject = ("right", co.clock["right"] + 2.0)

    sim.on_step = trigger
    co.activate("right")
    right.start()

    def stage():
        c = CoordArm(lambda e: None, "left")
        co.local.arm = "left"
        c.call("enable")
        goal = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"]
        r = c.call("move", goal=goal, settle=False)
        state["staged"] = dict(ok=r.get("ok", True), t=round(co.clock["left"], 2), reason=r.get("reason") or r.get("error"))
        co.idle("left")

    if mode in ("parallel", "stop"):
        co.activate("left")
        sim.both_moving = True
        st = threading.Thread(target=stage, daemon=True)
        st.start()

    left = None
    deadline = time.time() + 1500
    while time.time() < deadline:
        time.sleep(0.02)
        for job, arm in ((right, "right"), (left, "left")):
            if job is None:
                continue
            s = [x for x in statuses(job) if x.startswith("STOPPED")]
            if s and co.stopped is None:
                co.stop_all(arm, s[0])
            if co.stopped is not None and state["stop_at"] is None:
                state["stop_at"] = round(co.now(), 2)
                state["left_q_at_stop"] = dict(sim.raw["left"])
            if job.finished and co.state[arm] != "done":
                co.idle(arm, done=True)
            if job is right and job.finished:
                sim.both_moving = False
        start_left = left is None and (
            (mode == "sequential" and right.finished) or
            (mode != "sequential" and state["triggered"] is not None and (state["staged"] is not None)) or
            (mode != "sequential" and right.finished and state["staged"] is not None))
        if start_left:
            if co.stopped is not None:
                break
            if state["triggered"] is None:
                state["triggered"] = round(co.clock["right"], 2)
                co.log("left_go", why="right finished")
                co.activate("left", at=co.clock["right"])
            with co.cv:
                try:
                    row_l = click_free(sim, "B", xy=B)
                except Exception as exc:          # nothing seen at B
                    row_l = None
                    state["left_error"] = f"{type(exc).__name__}: {exc}"
            if row_l is None:
                co.idle("left", done=True)
                break
            rest = left_rest if mode != "sequential" else None
            left = make_grasp(sim, "left", row_l, T, keys, rest_raw=rest, place_yaw_deg=left_place_yaw_deg)
            left.start()
        if right.finished and (left is not None and left.finished or co.stopped is not None and
                               (left is None or left.finished)):
            break
    for a in ("left", "right"):
        co.idle(a, done=True)

    tile_i = sim.tile_index("W02u")
    tile = sim.tile_state(tile_i)
    at_T = float(np.linalg.norm(np.array(tile["xyz_mm"][:2]) - T))
    stops = {a: next((x for x in statuses(j) if x.startswith("STOPPED")), None)
             for a, j in (("right", right), ("left", left)) if j is not None}
    held_still = None
    if state["left_q_at_stop"] is not None:
        held_still = max(abs(sim.raw["left"][j] - state["left_q_at_stop"][j]) for j in cs.ARM)
    res = dict(mode=mode, seed=seed, level=LEVEL, buffer_yaw_deg=buffer_yaw_deg, left_place_yaw_deg=left_place_yaw_deg,
               place_yaw_got={a: getattr(j, 'place_yaw_got', None) for a, j in (('right', right), ('left', left)) if j is not None},
               turn_s=round(max(co.clock.values()), 1), right_end_s=round(co.clock["right"], 1),
               left_end_s=round(co.clock["left"], 1), left_go_s=state["triggered"], staged=state["staged"],
               tile=tile, tile_from_T_mm=round(at_T, 1), stops=stops, stop_at_s=state["stop_at"],
               left_moved_after_stop_raw=held_still,
               true_gap_mm=[round(state_v, 1) if isinstance(state_v, float) else state_v for state_v in sim.true_gap],
               planned_gap_mm=[round(co.min_gap[0], 1), co.min_gap[1]],
               gap_both_moving_mm=[round(sim.gap_both[0], 1), sim.gap_both[1]] if sim.gap_both[1] is not None else None,
               disturbed=[d["tile"] for d in sim.disturbed][:8], coordinator=co.events[-40:],
               left_error=state.get("left_error"), wall_s=round(time.time() - t_wall, 1),
               runs={a: str(j.out) for a, j in (("right", right), ("left", left)) if j is not None})
    # flip_tile.YAW_TOL_DEG (12), copied: importing flip_tile here would load a second grasp_tile copy after
    # connected_sim.isolate_hardware ran (2026-12-15 incident)
    res["flip_off_deg"] = round(abs((tile["yaw_deg"] + 90) % 180 - 90), 1)   # as web_flip.choose measures it
    res["flip_ready"] = bool(res["flip_off_deg"] <= FLIP_YAW_TOL_DEG)
    res["ok"] = bool(mode != "stop" and not any(stops.values()) and tile["state"] in ("down", "up") and at_T <= 8
                     and res["flip_ready"]
                     and not res["disturbed"] and (res["true_gap_mm"][0] >= 15 if res["true_gap_mm"][0] else True)) \
        if mode != "stop" else bool(stops.get("right") and (left is None or stops.get("left") or left.finished)
                                     and (held_still is None or held_still <= 2))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    if video:
        try:
            sim.write_video(out / f"dual_turn_{mode}_s{seed}.mp4")
        except Exception as exc:
            res["video_error"] = str(exc)
    return res


def buffer_yaw(left_model, B):
    """Tile angle at the buffer that the left arm meets as it meets a wall tile at W39 (tile at 90 deg, square to
    its approach): then it grips across the 30 mm side with the wrist as in its own draw and sets the tile down at
    T clear of H16. Job 536: a tile left at the right arm's angle was gripped across its 22 mm side with the wrist
    turned 34 deg, and the jaw met the standing H16 above T."""
    d = np.asarray(B, float) - left_model.base[:2] * 1000
    return float(round((np.degrees(np.arctan2(d[1], d[0])) + 91.0 + 90) % 180 - 90, 1))


def probe_init(probe):
    probe.survey = json.loads(cs.SURVEY_JSON.read_text())
    return probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sequential", "parallel", "stop"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--buffer-yaw", type=float, default=None,
                    help="tile angle the right sets down at the buffer (job 538: 51 deg asked, the wrist reached 97 "
                         "and the rising jaw hit the tile; default: as the wrist holds it)")
    ap.add_argument("--left-place-yaw", type=float, default=0.0,
                    help="tile angle the left sets down at T (job 536: as held, the jaw met H16; job 540: 90 and 0 "
                         "both clear. 0 leaves the long side within the flip's 12 deg of +X, so web_flip flips it where "
                         "it lies; 90 left it at -85 deg and the flip would first carry it elsewhere)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=cs.OUT / "dual_turn")
    a = ap.parse_args()
    r = run(a.mode, a.seed, a.video, a.out / f"{a.mode}{a.tag}_s{a.seed}", a.buffer_yaw, a.left_place_yaw)
    print("RESULT " + json.dumps({k: v for k, v in r.items() if k != "coordinator"}, default=float), flush=True)


if __name__ == "__main__":
    main()
