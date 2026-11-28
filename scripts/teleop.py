"""Leader-follower teleoperation: move the RIGHT arm by hand (torque off, only read); the LEFT arm follows.

    sg dialout -c ".venv/bin/python scripts/teleop.py"

Mapping: the same joint angles through each arm's fitted map (real_joint_map_right.yaml ->
real_joint_map.yaml), so the left arm copies the right arm's shape; the gripper copies how far the right
gripper is open (fraction of its travel). The left arm is driven by arm_server.py fast stream mode, so
its approved streaming.fast limits apply (configs/motion.json: 200 counts/s, 600 counts/s^2; plus the
tracking check, ranges, alarms, and a 100 ms watchdog: if this program stalls the left arm brakes to a
stop by itself). --slow uses the ordinary streaming limits (100 counts/s, 100 counts/s^2) instead.

Every target is checked first, with the LEFT arm's model:
  * inside the left arm's reviewed ranges (5-count margin; a leader joint beyond them is held at the edge);
  * gripper housing, camera and jaws at least --floor-mm above the table;
  * every left-arm body at least --gap-mm from every right-arm body.
A target failing a check is not sent: the left arm holds its last safe target until the leader is
back in a safe pose (the terminal shows why it holds).

Start (auto-match): the left arm switches torque on where it rests; after you press Enter it moves SLOWLY
(V_APPROACH, about 3.5 deg/s) along a straight joint path to the right arm's pose, every step checked as
above, then follows normally. Keep the right arm still until it says "matched".
Keys (type, then Enter):  q  finish: the left arm returns to its start pose by itself (slowly, checked), then torque off
                          s  stop: the left arm brakes and holds; then Enter releases (support it first)
Ctrl+C is the same as s. The server streams in segments of at most 60 s (its approved limit); between
segments the left arm briefly slows to a stop.
"""
import argparse
import json
import os
import queue
import select
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grasp_tile import WS, runs_dir  # noqa: E402
from real_arm_model import ARM, RealArmModel  # noqa: E402
from touch_guide import Joints  # noqa: E402

DT = 1 / 30
SEGMENT_S = 50.0          # restart the stream before the server's 60 s limit
STALE_S = 0.4             # leader reading older than this: hold
RANGE_MARGIN = 5          # counts inside the left arm's reviewed ranges
V_APPROACH = 40.0         # counts/s: the left arm's speed while it comes to the right arm's pose (auto-match)
MATCHED = 15              # counts: auto-match is done when every joint is this close
GRIP_LEADER = (2057, 2767)   # right gripper closed / widest approved
GRIP_FOLLOWER = (2047, 2494)  # left gripper closed / the open width the stand-up uses


class Server:
    """One arm's arm_server.py (the LEFT arm unless arm= says otherwise), with replies and stream state
    lines read on a thread."""

    def __init__(self, arm="left"):
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        self.arm = arm
        env = dict(os.environ, SO101_ARM=arm)   # never let an inherited SO101_ARM pick the other arm
        self.p = subprocess.Popen([str(WS / "scripts/run.sh"), "python", "scripts/arm_server.py", "--allow-motion"],
                                  cwd=WS, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.q = queue.Queue()
        self.n = 0
        self.state = None
        threading.Thread(target=self._read, daemon=True).start()
        self.hello = self.get(30)
        if not self.hello.get("ready"):
            raise RuntimeError(f"{arm} motor server not ready: {self.hello}")
        if not self.hello.get("streaming"):
            raise RuntimeError(f"streaming is not approved for the {arm} arm")

    def _read(self):
        for line in self.p.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "state" in m:
                self.state = m["state"]
            else:
                self.q.put(m)
        self.q.put(None)

    def get(self, timeout):
        m = self.q.get(timeout=timeout)
        if m is None:
            raise RuntimeError(f"{self.arm} motor server exited")
        return m

    def send(self, **msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def call(self, cmd, timeout=120, **kw):
        self.n += 1
        self.send(id=self.n, cmd=cmd, **kw)
        while True:
            m = self.get(timeout)
            if m.get("id") == self.n:
                return m

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


class Mapper:
    def __init__(self, floor_m, gap_m, mirror_pan=False):
        self.L, self.R = RealArmModel(arm="left"), RealArmModel(arm="right")
        self.floor, self.gap, self.mirror = floor_m, gap_m, mirror_pan
        # 5 counts inside the reviewed ranges (the server refuses anything outside them); the planning margin
        # of 30 would refuse the left arm's own rest pose (elbow 2829 of 2841).
        self.lo = {n: self.L.ranges[n][0] + RANGE_MARGIN for n in ARM}
        self.hi = {n: self.L.ranges[n][1] - RANGE_MARGIN for n in ARM}

    def bodies(self, model, q):
        """Points along the arm: each body origin, 4 points along every link to the next body, and the
        fixed-jaw tip (body origins alone would miss two links crossing mid-segment)."""
        model._fk(q)
        pos = model.d.xpos + model.base
        parent = model.m.body_parentid
        pts = [pos[parent[i]] + s * (pos[i] - pos[parent[i]])
               for i in range(2, model.m.nbody) for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        return np.array(pts + [model.tip(q)])

    def map(self, leader_raw):
        """The left arm's raw goal (dict, not yet checked) and gripper goal for this leader reading."""
        q = self.R.q(leader_raw).copy()
        if self.mirror:
            q[0] = -q[0]
        raw = np.rint(self.L.zero + self.L.sign * q * 4096 / (2 * np.pi)).astype(int)
        f = np.clip((leader_raw["gripper"] - GRIP_LEADER[0]) / (GRIP_LEADER[1] - GRIP_LEADER[0]), 0.0, 1.0)
        # A leader joint past the left arm's range: the left goes as far as it may on that joint (e.g. the right
        # elbow folds further at rest than the left's range allows). The checks below still apply.
        goal = {n: int(min(max(v, self.lo[n]), self.hi[n])) for n, v in zip(ARM, raw)}
        return goal, int(round(GRIP_FOLLOWER[0] + f * (GRIP_FOLLOWER[1] - GRIP_FOLLOWER[0])))

    def check(self, goal, leader_raw):
        """None if the left arm may be sent to goal with the right arm at leader_raw, else the reason."""
        out = [n for n in ARM if not self.lo[n] <= goal[n] <= self.hi[n]]
        if out:
            return "outside the left arm's range: " + ", ".join(f"{n} {goal[n]}" for n in out)
        ql = self.L.q(goal)
        low = self.L.lowest_body(ql, include_jaws=True)
        if low < self.floor:
            return f"left gripper would be {low * 1000:.0f} mm above the table (min {self.floor * 1000:.0f})"
        d = np.linalg.norm(self.bodies(self.L, ql)[:, None] - self.bodies(self.R, self.R.q(leader_raw))[None], axis=2).min()
        if d < self.gap:
            return f"the arms would come within {d * 1000:.0f} mm of each other (min {self.gap * 1000:.0f})"
        return None

    def target(self, leader_raw):
        """(left raw goal dict, left gripper goal, None) or (None, None, reason)."""
        goal, g = self.map(leader_raw)
        why = self.check(goal, leader_raw)
        return (None, None, why) if why else (goal, g, None)


def end_stream(srv):
    """Ask a running stream to brake to a stop and wait for its end (harmless when no stream runs)."""
    try:
        srv.send(cmd="stream_end")
        t_end = time.monotonic() + 5
        while time.monotonic() < t_end:
            try:
                m = srv.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if m is None or "summary" in m or m.get("ok") is False:
                return
    except Exception:
        pass


def key_pressed():
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower() or "\n"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--floor-mm", type=float, default=20.0, help="lowest the left gripper (incl. jaws) may go")
    ap.add_argument("--gap-mm", type=float, default=80.0, help="closest any two arm bodies may come")
    ap.add_argument("--mirror-pan", action="store_true", help="mirror shoulder_pan instead of copying it")
    ap.add_argument("--slow", action="store_true", help="ordinary streaming limits (100 counts/s) instead of fast")
    a = ap.parse_args()
    if a.floor_mm < 10 or a.gap_mm < 50:
        ap.error("--floor-mm below 10 or --gap-mm below 50 is not allowed")
    mapper = Mapper(a.floor_mm / 1000, a.gap_mm / 1000, a.mirror_pan)
    out = runs_dir() / datetime.now().strftime("%Y%m%d-%H%M%S-teleop")
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def note(**ev):
        log.append(dict(ev, t=round(time.monotonic(), 3)))

    leader = Joints(False, arm="right", hz=20)
    deadline = time.monotonic() + 15
    while leader.latest is None and not leader.error and time.monotonic() < deadline:
        leader.poll()
        time.sleep(0.05)
    if leader.latest is None:
        raise SystemExit(f"right arm (leader) not readable: {leader.error or 'no reading'}. "
                         "Its torque must be off and nothing else may hold its port.")
    print("Leader (right arm) is being read; its torque is off: move it by hand.", flush=True)

    srv = Server()
    fast = None if a.slow else (srv.hello["streaming"].get("fast") or {})
    if fast is not None and fast.get("approved") is not True:
        srv.close()
        raise SystemExit("fast streaming is not approved for the left arm (configs/motion.json streaming.fast); "
                         "use --slow for the ordinary 100 counts/s")
    speed = fast["max_speed_raw_per_s"] if fast else srv.hello["streaming"]["max_speed_raw_per_s"]
    print(f"Left arm follows at up to {speed} counts/s (about {speed * 360 / 4096:.0f} deg/s)"
          + ("" if fast else " (--slow)") + ".", flush=True)
    note(event="limits", fast=fast is not None, max_speed=speed)
    start = {n: srv.hello["pos"][n] for n in ARM}
    print("Left arm: switching torque on where it rests.", flush=True)
    r = srv.call("enable")
    if not r.get("ok"):
        raise SystemExit(f"left arm enable failed: {r}")
    note(event="enable", pos=r["pos"])
    torque = True
    try:
        print("\nSTEP 1 - AUTO-MATCH: the LEFT arm will move SLOWLY (about 3.5 deg/s) to copy the RIGHT arm's pose,\n"
              "         checking every step against the table and the right arm. Keep the right arm STILL meanwhile.\n"
              "         Press Enter to start (s + Enter to cancel).", flush=True)
        while True:
            leader.poll()
            k = key_pressed()
            if k == "s":
                raise KeyboardInterrupt
            if k is not None:
                break
            time.sleep(0.05)
        note(event="auto_match_start", leader=leader.latest)
        cmd = {n: float(start[n]) for n in ARM}   # the left arm's commanded pose while auto-matching
        approaching = True
        returning = False
        holding_reason, sent_goal, sent_g = None, dict(start), None
        hold_printed = (None, 0.0)                          # (kind, time) of the last HOLDING line
        while True:  # one stream segment per pass
            srv.n += 1
            sid = srv.n
            srv.send(id=sid, cmd="stream_start", dt=DT, gripper=True, label="teleop", log_dir=str(out),
                     **({"fast": True} if fast else {}))
            first = srv.get(10)
            if not first.get("ok"):
                raise RuntimeError(f"stream refused: {first}")
            seg_t0 = next_t = time.monotonic()
            ended = None
            quit_now = False
            while True:
                leader.poll()
                k = key_pressed()
                if k == "s":
                    raise KeyboardInterrupt
                if k == "q" and not returning:
                    returning = True
                    note(event="return_start")
                    print("\nSTEP 3 - RETURN: the LEFT arm goes back to its start pose by itself (slowly, checked), then\n"
                          "         releases. Keep the right arm still and clear of the left arm.\n", flush=True)
                fresh = leader.latest_t is not None and time.monotonic() - leader.latest_t < STALE_S
                goal, g, why = mapper.target(leader.latest) if fresh else (None, None, "leader reading stale")
                if returning:
                    # Step back toward the start pose; each step checked against the table and the right arm.
                    gap = max(abs(start[n] - cmd[n]) for n in ARM)
                    if gap <= MATCHED:
                        quit_now = True
                        goal = dict(start)
                    else:
                        f = min(1.0, V_APPROACH * DT / gap)
                        nxt = {n: cmd[n] + f * (start[n] - cmd[n]) for n in ARM}
                        step = {n: int(round(v)) for n, v in nxt.items()}
                        why = mapper.check(step, leader.latest) if fresh else "leader reading stale"
                        if why is None:
                            cmd, goal = nxt, step
                            if time.monotonic() - getattr(main, "_last_approach_print", 0) > 2.0:
                                main._last_approach_print = time.monotonic()
                                print(f"  returning: {gap:.0f} counts to go", flush=True)
                        else:
                            goal = None
                    g = GRIP_FOLLOWER[0]   # close the gripper on the way back, as at rest
                elif goal is not None and approaching:
                    # Step along the straight joint path toward the leader's pose; every step is checked too.
                    gap = max(abs(goal[n] - cmd[n]) for n in ARM)
                    if gap <= MATCHED:
                        approaching = False
                        note(event="matched")
                        print("\nSTEP 2 - FOLLOW: matched! The LEFT arm now copies the RIGHT arm. Move the right arm slowly.\n"
                              "         To finish: type q + Enter (the left arm then returns to its start pose by itself).\n"
                              "         To stop at once: type s + Enter (or Ctrl+C); the left arm holds, then you release it.\n",
                              flush=True)
                    else:
                        f = min(1.0, V_APPROACH * DT / gap)
                        nxt = {n: cmd[n] + f * (goal[n] - cmd[n]) for n in ARM}
                        step = {n: int(round(v)) for n, v in nxt.items()}
                        why = mapper.check(step, leader.latest)
                        if why is None:
                            cmd = nxt
                            goal = step
                            if time.monotonic() - getattr(main, "_last_approach_print", 0) > 2.0:
                                main._last_approach_print = time.monotonic()
                                print(f"  auto-matching: {gap:.0f} counts to go", flush=True)
                        else:
                            goal = None
                if goal is not None:
                    sent_goal, sent_g = goal, g
                    if not approaching and not returning:
                        cmd = {n: float(v) for n, v in goal.items()}   # where a later return starts from
                    if holding_reason:
                        print("  following again", flush=True)
                        note(event="resume")
                        hold_printed = (None, 0.0)
                    holding_reason = None
                else:
                    kind = why.split(":")[0].split(" would")[0]
                    if kind != hold_printed[0] or time.monotonic() - hold_printed[1] > 1.0:
                        print(f"  HOLDING: {why}", flush=True)
                        hold_printed = (kind, time.monotonic())
                    if holding_reason is None or kind != holding_reason.split(":")[0].split(" would")[0]:
                        note(event="hold", why=why)
                    holding_reason = why
                if sent_goal is not None:
                    srv.send(q=sent_goal, g=sent_g)   # the last safe target (held while unsafe)
                try:
                    m = srv.q.get_nowait()
                except queue.Empty:
                    m = None
                if m is None and not srv.p.poll() is None:
                    raise RuntimeError("left motor server exited")
                if m is not None and m.get("id") == sid:
                    ended = m
                    break
                if quit_now or time.monotonic() - seg_t0 > SEGMENT_S:
                    srv.send(cmd="stream_end")
                    while True:
                        m = srv.get(10)
                        if m.get("id") == sid:
                            ended = m
                            break
                    break
                next_t += DT
                time.sleep(max(0.0, next_t - time.monotonic()))
            reason = (ended.get("summary") or {}).get("reason")
            note(event="segment_end", ok=ended.get("ok"), reason=reason, error=ended.get("error") or ended.get("reason"),
                 summary=ended.get("summary"))
            if not ended.get("ok") or reason not in ("end", "timeout", "watchdog"):
                raise RuntimeError(f"left arm stopped: {ended.get('reason') or ended.get('error') or reason}")
            if reason == "watchdog":
                print("  (this program stalled for >100 ms; the left arm braked; continuing)", flush=True)
            if quit_now:
                break
        r = srv.call("release")
        torque = not r.get("ok")
        print("Finished. Left arm torque released." if not torque else f"RELEASE FAILED: {r}", flush=True)
        note(event="release", reply=r)
    except KeyboardInterrupt:
        print("\nSTOP: ending the stream; the left arm brakes and holds.", flush=True)
        note(event="stop")
        end_stream(srv)
    except Exception as exc:
        print(f"\nSTOPPED: {exc}", flush=True)
        note(event="error", error=str(exc))
        end_stream(srv)
    finally:
        try:
            if torque:
                input("The LEFT arm is holding. Support it, then press Enter to release its torque. ")
                r = srv.call("release", timeout=30)
                print("Torque released." if r.get("ok") else f"RELEASE FAILED: {r}. Cut motor power.", flush=True)
        finally:
            srv.close()
            if leader.proc is not None:
                leader.proc.stdin.close()
            (out / "teleop.json").write_text(json.dumps({"args": vars(a), "start": start, "events": log}, indent=1) + "\n")
            print(f"Log: {out}", flush=True)


if __name__ == "__main__":
    main()
