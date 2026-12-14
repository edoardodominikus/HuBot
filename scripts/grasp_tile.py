"""Supervised pick of one mahjong tile with the real left SO-101, with live camera view.

    scripts/grasp_tile.py --inspect-target --target SNAPSHOT --survey SURVEY --table-pose POSE

Dashboard snapshots are diagnostic only. Both --dry-run and --grasp involve real
motion and require verified geometry and live authorization.

Steps (each waits for your key press):
  1. find the tile with the overhead camera
  2. torque on, move via hover_test to 80 mm above the tile
  3. align with the wrist camera until the tile is under the jaw centre (< 3 mm),
     turn the wrist so the jaws close across the tile's short side
  4. descend slowly to 30 mm above the tile and align again   (dry run ends here)
  5. open the gripper, descend to grasp height, close, lift 2 cm, put it back
  6. return via hover_test to rest and release torque

Window keys: c = continue at a prompt, SPACE = stop now (arm freezes where it is),
r = release torque after a stop (support the arm first), h = return to rest after
a stop, q = quit (only when torque is off).
Motor limits are enforced by so101_workspace/scripts/arm_server.py; it also needs
grasp.approved in configs/motion.json. The arm never waits at a stretched-out pose
for more than 2 minutes, and returns to rest if any motor reaches 55 C.
"""

import argparse
import json
import os
import queue
import re
import subprocess
import textwrap
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pin_target import match_target, pickup_candidate
from camera_feeds import overhead_feed, wrist_feed  # noqa: E402
from camera_view import PANEL, overlay_overhead, overlay_wrist, text  # noqa: E402
from detect_tile import TableView, detect, draw  # noqa: E402
from real_arm_model import ARM, WS, RealArmModel, detect_tile_wrist  # noqa: E402

TILE_TOP = 0.014          # tile lying flat (measured 30 x 22 x 14 mm)
HOVER_ABOVE = 0.080       # jaw tips above the tile top while aligning
DRY_ABOVE = 0.045         # last wrist alignment (and end of the dry run) this far above the tile top
GRASP_TIP_Z = 0.007       # jaw tips above the table when closing
LIFT = 0.020
DESCEND_STEP = 0.015
ALIGN_TOL_MM = 3.0
ALIGN_MAX_MM = 25.0       # largest correction trusted from one wrist measurement at hover height
LOW_ALIGN_MAX_MM = 8.0    # ... and once low
TILE_SHORT_MM = 22.0      # tile width across which the jaws close (measured)
JAW_CLEAR_MM = 6.0        # gap between the fixed jaw and the tile edge before closing
JAWS_TOUCH = 2058         # gripper raw where the empty jaws meet (2026-11-19 test)
HOLD_LIMIT_S = 120
TEMP_LIMIT_C = 55
CONTACT_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
CONTACT_ZONE = 0.025      # contact checks only when the jaw tips go below tile top + this
MIN_TIP_PATH_MM = 40
MIN_LINK_PATH_MM = 60


def runs_dir():
    """Where run logs, snapshots and videos go: MAHJONG_RUNS_DIR (tests use a temp dir), else configs/storage.json
    runs_dir when its drive is mounted (the data HDD), else outputs/grasp_runs."""
    env = os.environ.get("MAHJONG_RUNS_DIR")
    if env:
        return Path(env)
    try:
        cfg = json.loads((ROOT / "configs/storage.json").read_text())
        p = Path(cfg["runs_dir"])
        if p.parent.is_dir():
            return p
        print(f"Note: {p.parent} is not available (data HDD not mounted?); saving this run under outputs/grasp_runs",
              flush=True)
    except (OSError, KeyError, ValueError):
        pass
    return ROOT / "outputs/grasp_runs"


class Halt(Exception):
    """Stop where we are: the arm holds and the operator decides (release or return)."""


class AutoReturn(Exception):
    """Go back to rest without waiting (hold time or temperature limit)."""


class ArmClient:
    def __init__(self, log):
        self.log = log
        self.p = subprocess.Popen(["./scripts/run.sh", "python", "scripts/arm_server.py", "--allow-motion"], cwd=WS,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()
        self.n = 0
        self.hello = self._reply(0)

    def _send(self, msg):
        with self.lock:
            try:
                self.p.stdin.write(json.dumps(msg) + "\n")
                self.p.stdin.flush()
            except (ValueError, OSError) as exc:   # closed by the window (main thread) or the server exited
                raise Halt(f"motor server connection closed ({exc.__class__.__name__})") from None

    def _reply(self, mid):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Halt("motor server exited (see the terminal for its message)")
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id") == mid:
                return r

    def call(self, cmd, **kw):
        self.n += 1
        msg = dict(id=self.n, cmd=cmd, **kw)
        self._send(msg)
        r = self._reply(self.n)
        self.log({"call": msg, "reply": {k: v for k, v in r.items() if k != "id"}})
        return r

    def stop(self):
        try:
            self._send({"id": "stop", "cmd": "stop"})
        except Exception:
            pass

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


class Grasp(threading.Thread):
    def __init__(self, args, model, view, feeds):
        super().__init__(daemon=True)
        self.a, self.model, self.view = args, model, view
        self.overhead, self.wrist = feeds
        self.selected = getattr(args,"selected",None)
        self.top_m = self.selected["geometry"]["center_mm"][2]/1000 if self.selected else TILE_TOP
        self.keys = queue.Queue()
        self.client = None
        self.q = None
        self.tiles_overhead = []
        self.wrist_tiles = []
        self.status = "starting"
        self.prompt = None
        self.offset_mm = None
        self.temps = {}
        self.torque_on = False
        self.finished = False
        self.stop_requested = False
        self.extended = False
        self.grip_raw = None
        self.prompt_keys = ()
        self.gate_started = None
        self.hold_limit_active = False
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = runs_dir() / f"{stamp}-{'dry' if args.dry_run else 'grasp'}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.poses = json.loads((WS / "configs/poses.json").read_text())

    # Helpers ------------------------------------------------------------------
    def log(self, ev):
        ev = dict(ev, t=round(time.monotonic(), 2))
        self.events.append(ev)
        (self.out / "events.json").write_text(json.dumps(self.events, indent=1) + "\n")

    def say(self, s):
        self.status = s
        print(s, flush=True)
        self.log({"status": s})

    def snapshot(self, name):
        for feed, tag in ((self.overhead, "overhead"), (self.wrist, "wrist")):
            f, _ = feed.get()
            if f is not None:
                cv2.imwrite(str(self.out / f"{name}_{tag}.png"), f)

    def request_stop(self):
        self.stop_requested = True
        if self.client is not None:
            self.client.stop()
        self.keys.put("stop")

    def check(self, r, what):
        if r.get("ok"):
            if "pos" in r:
                self.q = self.model.q(r["pos"])
            return r
        if r.get("contact"):
            if "pos" in r and r["pos"]:
                self.q = self.model.q(r["pos"])
            return r
        raise Halt(f"{what}: {r.get('reason') or r.get('error') or 'stopped'}")

    def gate(self, prompt, keys=("c",), hold_limit=True, stop_ends=True):
        """Wait for one of `keys`. stop_ends=False: SPACE (a stop) does not end the wait; used while the arm
        holds after a stop, where only the operator's r/h may decide."""
        if getattr(self.a, "auto", False) and keys == ("c",) and self.torque_on:
            # --auto: only the first prompt (before torque) waits; SPACE still stops everything.
            if self.stop_requested:
                raise Halt("stop pressed")
            self.log({"auto_continue": prompt})
            print(f"[auto] {prompt}", flush=True)
            return "c"
        self.prompt = prompt
        self.prompt_keys = keys
        self.gate_started = time.monotonic()
        self.hold_limit_active = hold_limit
        last_temp = 0.0
        print(prompt, flush=True)
        print(">>> PRESS " + " or ".join(k.upper() for k in keys) + " in the window <<<", flush=True)
        try:
            while True:
                if self.stop_requested:
                    if stop_ends:
                        raise Halt("stop pressed")
                    self.stop_requested = False
                try:
                    k = self.keys.get(timeout=0.1)
                except queue.Empty:
                    k = None
                if k == "stop":
                    if stop_ends:
                        raise Halt("stop pressed")
                    continue
                if k in keys:
                    return k
                if self.torque_on and time.monotonic() - last_temp > 10:
                    self.check_temps()
                    last_temp = time.monotonic()
                if hold_limit and self.torque_on and self.extended and time.monotonic() - self.gate_started > HOLD_LIMIT_S:
                    raise AutoReturn(f"waited {HOLD_LIMIT_S} s at a stretched-out pose")
        finally:
            self.prompt = None

    def check_temps(self):
        r = self.client.call("temps")
        if r.get("ok"):
            self.temps = r["temps"]
            hot = {j: t for j, t in self.temps.items() if t >= TEMP_LIMIT_C}
            if hot:
                raise AutoReturn(f"motor temperature limit: {hot}")

    def move(self, raw, what, **kw):
        if self.stop_requested:
            raise Halt("stop pressed")
        r = self.check(self.client.call("move", goal=raw, **kw), what)
        if r.get("ok"):
            self.check_temps()
        return r

    def tip_mm(self):
        return self.model.tip(self.q) * 1000

    def plan(self, goal_m, roll=None, seed=None):
        roll = self.q[4] if roll is None else roll
        q, err, tilt = self.model.ik(np.asarray(goal_m, float), roll, self.q if seed is None else seed)
        if err > 0.004:
            raise Halt(f"cannot reach {np.round(np.asarray(goal_m) * 1000).tolist()} mm (IK error {err * 1000:.0f} mm)")
        if tilt > 30:
            raise Halt(f"fingers would be {tilt:.0f} deg from vertical")
        return q, self.model.raw(q)

    def check_path(self, qa, qb, low_ok_mm=None):
        tip, link = self.model.path_minima(qa, qb)
        tip_min = MIN_TIP_PATH_MM if low_ok_mm is None else low_ok_mm
        if tip * 1000 < tip_min - 1 or link * 1000 < MIN_LINK_PATH_MM:
            raise Halt(f"planned path too close to the table (jaw tip {tip * 1000:.0f} mm, links {link * 1000:.0f} mm)")

    # Phases -------------------------------------------------------------------
    def find_tile(self):
        while True:
            frame = self.overhead.wait_newer(time.monotonic(), timeout=5)
            tiles, _ = detect(self.view.warp(frame))
            self.tiles_overhead = tiles
            if tiles:
                if self.selected:
                    geo=self.selected["geometry"]
                    try:
                        t=match_target(tiles,geo["center_mm"][:2],geo["yaw_deg"])
                    except ValueError as exc:
                        raise Halt(str(exc)) from exc
                    self.log({"target_id":self.selected["target_id"],"measured_top_mm":self.top_m*1000})
                elif len(tiles)==1:
                    t,=tiles
                else:
                    raise Halt("Ambiguous overhead detections")
                self.log({"overhead_tile": {k: t[k] for k in ("x_mm", "y_mm", "yaw_deg", "size_mm")}})
                return t
            self.gate("No tile found by the overhead camera. Place one on the table, then press c to look again.")

    def align(self, z, max_mm, iters, *, tile_size_mm=None):
        off = None
        for i in range(iters):
            time.sleep(0.4)
            self.check(self.client.call("positions"), "read positions")
            for attempt in range(4):
                if self.stop_requested:
                    raise Halt("stop pressed")
                frame = self.wrist.wait_newer(time.monotonic(), timeout=5)
                tiles, _, _ = detect_tile_wrist(self.model, frame, self.q, z=self.top_m, tile_size_mm=tile_size_mm)
                if tiles or attempt == 3:
                    break
                time.sleep(0.2)
            tip = self.tip_mm()
            if self.selected:
                geo=self.selected["geometry"]
                try:
                    tiles=[match_target(tiles,geo["center_mm"][:2],geo["yaw_deg"])]
                except ValueError as exc:
                    raise Halt(str(exc)) from exc
            elif len(tiles)>1:
                raise Halt("Ambiguous wrist detections")
            self.wrist_tiles = tiles[:1]
            cv2.imwrite(str(self.out / f"align_z{int(z * 1000)}_{i}_wrist.png"), frame)
            if not tiles:
                raise Halt("tile not detected in four fresh wrist frames")
            t = tiles[0]
            off = np.array([t["x_mm"] - tip[0], t["y_mm"] - tip[1]])
            self.offset_mm = float(np.linalg.norm(off))
            self.log({"align": i, "tile_mm": [t["x_mm"], t["y_mm"]], "tip_mm": tip.round(1).tolist(),
                      "offset_mm": off.round(1).tolist(), "yaw_deg": t["yaw_deg"]})
            self.say(f"Wrist camera: tile is {self.offset_mm:.1f} mm from the jaw centre (dx {off[0]:+.1f}, dy {off[1]:+.1f})")
            if self.offset_mm <= ALIGN_TOL_MM:
                return t
            if self.offset_mm > max_mm:
                raise Halt(f"wrist camera says the tile is {self.offset_mm:.0f} mm away; more than the {max_mm:.0f} mm trusted here")
            qn, raw = self.plan([t["x_mm"] / 1000, t["y_mm"] / 1000, z])
            self.move(raw, "alignment move")
        if self.offset_mm > ALIGN_TOL_MM + 2:
            raise Halt(f"alignment did not converge ({self.offset_mm:.1f} mm)")
        return self.wrist_tiles[0]

    def move_tip_z(self, z, what, slow=True, contact=True):
        tip = self.model.tip(self.q)
        q, raw = self.plan([tip[0], tip[1], z])
        self.check_path(self.q, q, low_ok_mm=min(z, tip[2]) * 1000)
        g = self.client.hello["grasp"]
        kw = {}
        if slow:
            kw["speed"] = g["descend_speed_raw_per_s"]
        if contact:
            kw["contact"] = {"joints": CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]}
        return self.move(raw, what, **kw)

    def descend_to(self, z):
        while True:
            cur = self.model.tip(self.q)[2]
            if cur <= z + 0.002:
                return None
            nz = max(z, cur - DESCEND_STEP)
            r = self.move_tip_z(nz, f"descend to {nz * 1000:.0f} mm", contact=nz < self.top_m + CONTACT_ZONE)
            if r.get("contact"):
                self.say(f"Contact detected at jaw-tip height {self.tip_mm()[2]:.0f} mm: {r.get('reason')}")
                return r

    def gripper(self, goal, what, torque_limit=None):
        kw = {} if torque_limit is None else {"torque_limit": int(torque_limit)}
        r = self.client.call("gripper", goal=int(goal), **kw)
        if not r.get("ok"):
            raise Halt(f"{what}: {r.get('reason') or r.get('error')}")
        return r

    def go_home(self, why=""):
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
        try:
            self.gripper(lo, "close gripper")
        except Halt:
            pass
        tip = self.model.tip(self.q)
        if tip[2] < self.top_m + 0.05:
            self.move_tip_z(self.top_m + HOVER_ABOVE, "rise", slow=True, contact=False)
        self.move(self.poses["hover_test"]["raw"], "move to hover_test")
        self.move(self.rest, "move to rest")
        self.extended = False
        self.release()

    def release(self):
        try:
            r = self.client.call("release")
        except Halt as exc:
            # The connection is gone (window closed). The server then holds 15 s and releases torque itself.
            self.say(f"Could not send release ({exc}). The motor server holds 15 s after a disconnect, then "
                     "releases torque by itself: SUPPORT THE ARM.")
            return
        self.last_release = r
        if not r.get("ok"):
            self.say(f"RELEASE FAILED: {r}. Cut motor power.")
            return
        self.torque_on = False
        self.say("Torque released.")

    # Main sequence --------------------------------------------------------------
    def run(self):
        try:
            self.sequence()
        except AutoReturn as exc:
            try:
                self.go_home(str(exc))
            except Exception as exc2:
                self.halted(Halt(f"automatic return failed: {exc2}"))
        except Halt as exc:
            self.halted(exc)
        except Exception as exc:
            self.halted(Halt(f"{type(exc).__name__}: {exc}"))
        finally:
            self.snapshot("end")
            self.finished = True
            if self.client is not None and not self.torque_on:
                self.client.close()

    def halted(self, exc):
        self.say(f"STOPPED: {exc}")
        self.snapshot("stopped")
        if not self.torque_on:
            return
        self.stop_requested = False
        # 2026-11-25: the SPACE that caused this stop is still queued; it used to end this prompt at once and
        # release torque with the arm stretched out over the table. Drop stale stops; only r or h decides now.
        kept = []
        while True:
            try:
                k = self.keys.get_nowait()
            except queue.Empty:
                break
            if k != "stop":
                kept.append(k)
        for k in kept:
            self.keys.put(k)
        try:
            k = self.gate("STOPPED - arm is holding. Support it, then press r to release torque, or h to return to rest.",
                          keys=("r", "h"), hold_limit=False, stop_ends=False)
        except AutoReturn as exc:  # temperature limit while stopped
            k = "h"
            self.say(str(exc))
        except Halt:
            k = "r"
        if k == "h":
            try:
                self.go_home("after stop")
                return
            except Exception as exc2:
                self.say(f"Return failed: {exc2}")
                self.stop_requested = False
                try:
                    self.gate("Support the arm and press r to release torque.", keys=("r",), hold_limit=False,
                              stop_ends=False)
                except (Halt, AutoReturn):
                    pass
        self.release()

    def sequence(self):
        dry = self.a.dry_run
        tile = self.find_tile()
        self.say(f"Overhead camera: tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm")
        self.snapshot("start")
        self.gate(f"Tile at ({tile['x_mm']:.0f}, {tile['y_mm']:.0f}) mm. Clear the table around it. "
                  f"Press c to switch torque on and move 80 mm above it ({'DRY RUN' if dry else 'GRASP'}).")
        self.client = ArmClient(self.log)
        if not self.client.hello.get("ok"):
            raise Halt(f"motor server refused: {self.client.hello}")
        start = self.client.hello["pos"]
        q_rest = self.model.q(start)
        hover_test = self.poses["hover_test"]["raw"]
        q_ht = self.model.q(hover_test)
        goal = [tile["x_mm"] / 1000, tile["y_mm"] / 1000, self.top_m + HOVER_ABOVE]
        self.q = q_rest
        q_h, raw_h = self.plan(goal, roll=q_rest[4], seed=q_ht)
        self.check_path(q_rest, q_ht)  # before any torque: refuse a bad start pose while the arm is still limp
        self.check_path(q_ht, q_h)
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in ARM}
        if r["pos"].get("gripper", JAWS_TOUCH) > JAWS_TOUCH + 30:
            self.say("Closing the gripper first (an open jaw would confuse the wrist camera)")
            self.gripper(self.client.hello["ranges"]["gripper"][0], "close gripper")
        self.say("Moving to hover_test")
        self.move(hover_test, "move to hover_test", settle=False)  # pass-through waypoint
        self.extended = True
        self.say("Moving above the tile")
        self.move(raw_h, "move above the tile")
        self.snapshot("hover")

        z_h = self.top_m + HOVER_ABOVE
        t = self.align(z_h, ALIGN_MAX_MM, iters=4)
        roll, resid = self.model.roll_for_yaw(self.q, t["yaw_deg"])
        if abs(roll - self.q[4]) > np.deg2rad(3):
            self.say(f"Turning the wrist {np.degrees(roll - self.q[4]):+.0f} deg to match the tile angle ({t['yaw_deg']:+.0f} deg)")
            tip = self.model.tip(self.q)
            qn, raw = self.plan([tip[0], tip[1], z_h], roll=roll)
            self.move(raw, "wrist turn")
            t = self.align(z_h, ALIGN_MAX_MM, iters=3)
        self.snapshot("aligned_hover")
        lo, hi = self.client.hello["ranges"]["gripper"]
        self.gate(f"Aligned above the tile ({self.offset_mm:.1f} mm). Press c to descend slowly to "
                  f"{DRY_ABOVE * 1000:.0f} mm above it and align again.")
        r = self.descend_to(self.top_m + DRY_ABOVE)
        if r is not None:
            raise Halt(f"unexpected contact while still {DRY_ABOVE * 1000:.0f} mm above the tile")
        self.align(self.top_m + DRY_ABOVE, LOW_ALIGN_MAX_MM, iters=3)
        self.snapshot("low")
        if dry:
            self.gate(f"DRY RUN: jaws about {DRY_ABOVE * 1000:.0f} mm above the tile. Check by eye that the tile is "
                      "centred between the jaws, then press c to return to rest.")
            self.go_home("dry run complete")
            return
        tile_c = np.array([t["x_mm"], t["y_mm"]]) / 1000 if (t := (self.wrist_tiles or [None])[0]) else None
        if tile_c is None:
            raise Halt("lost the tile in the wrist camera")
        self.gate("Press c to open the gripper.")
        g = self.gripper(min(self.a.open_raw, hi), "open gripper")
        self.grip_raw = g["pos"]
        fixed, moving = self.model.jaw_tips(self.q, g["pos"])
        u = (moving - fixed)[:2]
        width = float(np.linalg.norm(u)) * 1000
        u = u / np.linalg.norm(u)
        need = self.a.tile_width + 2 * JAW_CLEAR_MM + 8
        self.say(f"Gripper open at {g['pos']}: jaws {width:.0f} mm apart (need {need:.0f})")
        if width < need:
            raise Halt(f"jaws only open {width:.0f} mm; need {need:.0f} mm for a {self.a.tile_width:.0f} mm tile")
        side = tile_c - u * (self.a.tile_width / 2 + JAW_CLEAR_MM) / 1000
        z_low = self.model.tip(self.q)[2]
        self.say(f"Moving the fixed jaw beside the tile: {np.round((side - self.model.tip(self.q)[:2]) * 1000, 1).tolist()} mm")
        q2, raw2 = self.plan([side[0], side[1], z_low])
        self.move(raw2, "move fixed jaw beside the tile")
        self.snapshot("jaws_open")
        self.gate("Check the wrist view: magenta = fixed jaw tip, orange = moving jaw tip. The tile should sit between "
                  "them, nearer the fixed jaw. If the moving jaw is on the wrong side, press SPACE. Else press c to descend.")

        r = self.descend_to(self.top_m - (TILE_TOP - GRASP_TIP_Z))
        if r is not None:
            self.move_tip_z(self.model.tip(self.q)[2] + 0.003, "back off 3 mm", contact=False)
        self.snapshot("grasp_height")
        self.gate(f"Jaw tips at about {self.tip_mm()[2]:.0f} mm above the table. Press c to close the gripper.")
        cap = round(self.a.grip_torque * 10)  # percent -> register units (1000 = 100%)
        g = self.gripper(lo, "close gripper", torque_limit=cap)
        holding = g["stalled"] and g["pos"] > JAWS_TOUCH + 25
        if holding:
            # Hold only `grip_squeeze` counts past the contact point: steady, gentle force.
            hold_goal = max(lo, g["pos"] - self.a.grip_squeeze)
            h = self.gripper(hold_goal, "set holding squeeze")
            self.say(f"Tile contact at {g['pos']}; holding with goal {hold_goal} "
                     f"({self.a.grip_squeeze} counts squeeze, torque cap {self.a.grip_torque:.0f}%) -> gripper at {h['pos']}")
            g = dict(g, hold_goal=hold_goal, hold_pos=h["pos"], torque_limit=cap)
        self.log({"grip": g, "holding": holding})
        self.snapshot("closed")
        if not holding:
            self.say(f"Missed: the jaws closed to {g['pos']} (empty is about {JAWS_TOUCH}).")
            self.gripper(min(self.a.open_raw, hi), "open gripper")
            self.move_tip_z(self.top_m + HOVER_ABOVE, "rise", contact=False)
            self.gate("Missed the tile. Press c to return to rest.")
            self.go_home("missed")
            return
        self.say(f"Gripping the tile (gripper at {g['pos']}). Lifting 2 cm.")
        self.move_tip_z(self.model.tip(self.q)[2] + LIFT, "lift", contact=False)
        self.snapshot("lifted")
        self.gate("Tile lifted 2 cm. Press c to put it back down.")
        self.move_tip_z(self.model.tip(self.q)[2] - LIFT + 0.002, "put down")
        self.gripper(min(self.a.open_raw, hi), "open gripper")
        self.move_tip_z(self.top_m + HOVER_ABOVE, "rise", contact=False)
        self.snapshot("put_back")
        self.go_home("grasp complete")


def compose(job, view, model):
    ov, _ = job.overhead.get()
    wr, _ = job.wrist.get()
    q = job.q
    left = np.zeros((720, 1280, 3), np.uint8) if ov is None else overlay_overhead(
        ov, view, job.tiles_overhead, None if q is None else model.tip(q) * 1000)
    target = getattr(job, "target_world", None)  # e.g. where stand_tile.py wants the tile placed
    if ov is not None and target is not None:
        pts = np.int32([view.project(w) for w in target])
        cv2.polylines(left, [pts], True, (0, 255, 0), 3)
        text(left, "place tile here", tuple(pts[0] + [8, -10]), col=(0, 255, 0), scale=1.0, thick=2)
    mid = np.zeros((720, 1280, 3), np.uint8) if wr is None else overlay_wrist(wr, model, q, job.wrist_tiles)
    if wr is not None and q is not None and job.grip_raw and job.grip_raw > JAWS_TOUCH + 30:
        fixed, moving = model.jaw_tips(q, job.grip_raw)
        for w, col in ((fixed, (255, 0, 255)), (moving, (0, 140, 255))):
            p = model.project(q, [w[0], w[1], job.top_m])[0]
            cv2.circle(mid, tuple(int(v) for v in p), 16, col, 4)
    right_feed = getattr(job, "wrist_right", None)
    if right_feed is None:
        top = np.hstack([cv2.resize(left, PANEL), cv2.resize(mid, PANEL)])
    else:
        # Left wrist (controls the arm) | overhead RGB-D camera in the centre | right wrist (view only).
        rw, _ = right_feed.get()
        right = np.zeros((720, 1280, 3), np.uint8) if rw is None else rw.copy()
        panels = []
        for img, label in ((mid, "LEFT wrist (arm camera)"), (left, "OVERHEAD RGB-D"), (right, "RIGHT wrist (view only)")):
            p = cv2.resize(img, PANEL)
            cv2.rectangle(p, (0, 0), (len(label) * 11 + 16, 28), (0, 0, 0), -1)
            text(p, label, (8, 20), 0.55, (255, 255, 255))
            panels.append(p)
        top = np.hstack(panels)
    W = top.shape[1]
    bar = np.zeros((190, W, 3), np.uint8)
    waiting = bool(job.prompt)
    stopped = waiting and "c" not in job.prompt_keys
    if waiting and not stopped:
        m = re.search(r"[Pp]ress c to ([^.]*)", job.prompt)
        banner, colour = "PRESS  C  " + (f"to {m.group(1)}" if m else "to continue"), (0, 200, 0)
    elif stopped:
        banner, colour = "PRESS  R = release torque (support the arm)    or    H = return to rest", (0, 0, 220)
    elif job.finished and not job.torque_on:
        banner, colour = "Finished. Torque is off. Press Q to close the window.", (180, 100, 0)
    else:
        banner, colour = "Working... no key needed.   SPACE = stop", (90, 90, 90)
    cv2.rectangle(bar, (0, 0), (W, 44), colour, -1)
    text(bar, banner[:95], (12, 31), 0.85, (255, 255, 255), 2)
    text(bar, job.status[:140], (10, 70), 0.55, (255, 255, 255))
    if waiting:
        for i, line in enumerate(textwrap.wrap(job.prompt, 130)[:3]):
            text(bar, line, (10, 96 + 22 * i), 0.52, (0, 255, 255))
    info = f"torque {'ON' if job.torque_on else 'off'}"
    if job.offset_mm is not None:
        info += f" | wrist offset {job.offset_mm:.1f} mm"
    if job.temps:
        info += " | temps " + " ".join(f"{k[:5]} {v}" for k, v in job.temps.items())
    if job.torque_on and job.extended and job.gate_started and waiting and job.hold_limit_active:
        info += f" | auto-return in {max(0, HOLD_LIMIT_S - (time.monotonic() - job.gate_started)):.0f} s"
    text(bar, info, (10, 172), 0.48, (200, 200, 200))
    text(bar, "c continue  SPACE stop  r release  h return  q quit", (W - 430, 186), 0.42, (150, 150, 150))
    out = np.vstack([top, bar])
    if waiting:
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), colour, 10)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect-target",action="store_true",help="Review a saved pin without opening cameras or motors")
    ap.add_argument("--target",required=True,type=Path)
    ap.add_argument("--survey",required=True,type=Path)
    ap.add_argument("--table-pose",required=True,type=Path)
    ap.add_argument("--arm",choices=("left","right"),default="left")
    mode.add_argument("--dry-run", action="store_true", help="Align and stop 30 mm above the tile; no grasp")
    mode.add_argument("--grasp", action="store_true", help="Pick the tile up 2 cm and put it back")
    ap.add_argument("--open-raw", type=int, default=2500, help="Gripper raw value for open jaws (2500 is about 56 mm)")
    ap.add_argument("--tile-width", type=float, default=TILE_SHORT_MM, help="Tile width across the jaws, mm")
    ap.add_argument("--grip-torque", type=float, default=15.0,
                    help="Gripper torque cap while gripping, percent of the motor's maximum (clamped by the server to the approved limit)")
    ap.add_argument("--auto", action="store_true",
                    help="Only the first prompt waits for c; the rest runs through (SPACE still stops)")
    ap.add_argument("--grip-squeeze", type=int, default=15,
                    help="How far past the contact point the gripper aims while holding, in counts (about 0.09 deg each)")
    a = ap.parse_args()
    if not 3 <= a.grip_torque <= 50:
        ap.error("--grip-torque must be between 3 and 50 percent (the server also clamps it to motion.json grasp.gripper_torque_limit_raw)")
    if not 0 <= a.grip_squeeze <= 60:
        ap.error("--grip-squeeze must be between 0 and 60 counts")
    import hashlib
    a.selected=json.loads(a.target.read_text())
    survey=json.loads(a.survey.read_text())
    if hashlib.sha256(a.table_pose.read_bytes()).hexdigest()!=survey["calibration"]:
        ap.error("Selected pose and survey differ")
    proposal=pickup_candidate(a.selected,survey,a.arm)
    print(json.dumps(proposal,indent=2))
    if a.inspect_target:
        return
    # A browser snapshot alone can never establish a live safety interlock.
    if proposal["blocks"] or not proposal["motion_allowed"]:
        ap.error("Motion blocked. " + ". ".join(proposal["blocks"]))
    if a.arm!="left" or os.environ.get("SO101_ARM","left")!="left":
        ap.error("Physical controller only supports the left arm")
    model = RealArmModel()
    view = TableView(a.table_pose,z_mm=a.selected["geometry"]["center_mm"][2])
    feeds = (overhead_feed(), wrist_feed())
    job = Grasp(a, model, view, feeds)
    job.start()
    gui_model = RealArmModel()  # separate MuJoCo scratch data for drawing (the planner uses `model`)
    win = "MahjongBot grasp (c continue, SPACE stop, r release, h return, q quit)"
    try:
        while True:
            cv2.imshow(win, compose(job, view, gui_model))
            k = cv2.waitKey(30) & 0xFF
            if k == ord(" "):
                job.request_stop()
            elif k in (ord("c"), ord("r"), ord("h")):
                job.keys.put(chr(k))
            elif k in (ord("q"), 27):
                if job.torque_on:
                    job.say("Torque is on: press SPACE to stop first, then r to release.")
                else:
                    break
            if job.finished and not job.torque_on and k == ord("q"):
                break
    finally:
        if job.torque_on:
            print("Window closed with torque on: stopping. Support the arm.", flush=True)
            job.request_stop()
        for f in feeds:
            f.stop()
        cv2.destroyAllWindows()
        if job.client is not None:
            job.client.close()
        print(f"Run folder: {job.out}")


if __name__ == "__main__":
    main()
