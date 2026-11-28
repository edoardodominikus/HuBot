"""Robot turn with a private "flip toward yourself" (upright hand, no extra camera).

The SO-101 wrist cannot point a held tile's face back at the robot, so instead
of turning the tile in the air the arm uses the table as a hinge:

  1. draw the tile from the wall face down (top-down grip on its two ends)
  2. lay it face down at the flip spot just right of the hand row, its far
     edge where the tile should end up standing
  3. pinch its two long sides near the robot-side end and lift that end up and
     forward on an arc: the far edge stays on the table, the tile turns inside
     the jaws and ends standing with its FACE TOWARD THE ROBOT. The face goes
     from pointing down to pointing at the robot, never at an opponent.
  4. the D435i behind the robot reads it, as it reads the rest of the hand
  5. flower: tip it away from the robot so it lands face up, move it flat to
     the flower area, then draw the tail replacement the same way
  6. discard the chosen hand tile face up (tuned upright discard)
  7. move the new tile from the flip spot straight into the gap

    MUJOCO_GL=egl PYTHONPATH=src:. python -m demos.lack_taiwanese_pivot --video
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demos.lack_setup import camera_toward
from demos.lack_taiwanese import face_up
from demos.lack_taiwanese_turn import VIDEO_SIZE, TaiwaneseTurn, TurnFailed
from demos.lack_wall_turn import camera_readout, place_held, tip_discard
from xlerobot_mahjong.scene import ROOT

X, Y, Z = np.eye(3)
INSET = (400, 300)
# Face down, glyph top (local +y) toward the robot: after the flip it points up.
FLAT_FOR_FLIP = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)


def gripper_frame(approach, close):
    a = approach / np.linalg.norm(approach)
    c = close - a * (close @ a)
    c /= np.linalg.norm(c)
    return np.column_stack((a, np.cross(c, a), c))


class PivotTurn(TaiwaneseTurn):
    def __init__(self, out, video):
        settings = yaml.safe_load((ROOT / "configs/lack_taiwanese.yaml").read_text())
        super().__init__(out, video, settings, video_name="pivot_turn.mp4")
        self.pt = self.settings["pivot_turn"]
        self.timeline = []
        m = self.scene.model
        prefix = self.arm.prefix if hasattr(self.arm, "prefix") else self.settings["turn"]["arm"] + "_"
        self.pins = [g for g in range(m.ngeom)
                     if (m.geom(g).name or "").endswith("jaw_pin") and m.geom(g).name.startswith(prefix)]
        self.pin_bits = {g: (int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in self.pins}
        self.pins_on(False)

    def pins_on(self, on):
        """The pins only take part in contact during the flip (the other grips
        were tuned on the flat stock pads)."""
        m = self.scene.model
        for g in self.pins:
            m.geom_contype[g] = self.pin_bits[g][0] if on else 0
            m.geom_conaffinity[g] = self.pin_bits[g][1] if on else 0

    def extra_cameras(self, cfg):
        pins = cfg["taiwanese"]["pivot_turn"].get("jaw_pins")
        if pins:
            cfg["robot"]["jaw_pins"] = pins
        stop = cfg["taiwanese"]["pivot_turn"].get("stop")
        if stop:
            sx, sy = cfg["taiwanese"]["pivot_turn"]["stand_xy_m"]
            half = np.array(stop["size_m"]) / 2
            # Its robot-side face is where the tile's far edge rests.
            cfg.setdefault("static_parts", {})["tile_stop"] = {
                "pos": [sx + 0.007 + half[0], sy, half[2]], "size": half.tolist()}
        cfg["camera_overrides"]["seat2_view"] = camera_toward([0.62, 0.0, 0.36], [-0.10, -0.03, 0.01], 42)
        cfg["camera_overrides"]["flip_closeup"] = camera_toward([-0.20, -0.32, 0.12], [-0.11, -0.215, 0.015], 40)

    # ---------- video ----------
    def frame(self, stage):
        bgr = super().frame(stage)
        w, h = INSET
        y = 60
        for title, camera in (("close-up of the flip spot", "flip_closeup"), ("seat 2 (opponent) view", "seat2_view")):
            image = cv2.cvtColor(self.scene.rgb(camera, w, h), cv2.COLOR_RGB2BGR)
            x = VIDEO_SIZE[0] - w - 12
            bgr[y : y + h, x : x + w] = image
            cv2.rectangle(bgr, (x - 2, y - 2), (x + w + 1, y + h + 1), (240, 240, 240), 2)
            cv2.rectangle(bgr, (x, y), (x + w, y + 26), (22, 22, 22), -1)
            cv2.putText(bgr, title, (x + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (246, 246, 246), 1, cv2.LINE_AA)
            y += h + 14
        return bgr

    def mark(self, label):
        self.timeline.append({"t_s": round(float(self.scene.data.time), 2), "step": label})

    def axes(self, tile):
        return self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)

    # ---------- motions ----------
    def lay_flat(self, tile, monitor, center_xy, rotation, stage):
        placement = {**self.pt["flat_place"], "center_m": [*center_xy, 0.0095]}
        for turn in (0.0, np.pi):
            target = Rotation.from_euler("z", turn).as_matrix() @ rotation
            try:
                place_held(self.scene, self.arm, tile, self.park, placement, monitor,
                           tile_rotation=target, park_after=False)
                return turn == 0.0
            except ValueError:
                continue
        raise TurnFailed(f"{stage}: no reachable flat placement")

    def flat_pick(self, tile, label, caption):
        for key, sign in (("flat_grasp", 1), ("flat_grasp_rev", -1)):
            self.turn[key] = {**self.pt["flat_grasp"], "close_sign": sign}
            try:
                return self.wall_draw(tile, label, key, caption)
            except TurnFailed as exc:
                if "ik_failed" not in str(exc):
                    raise
                self.report["operations"].pop()
        raise TurnFailed(f"{label}: no reachable flat grip")

    def flip_toward_robot(self, tile, monitor):
        """Lift the robot-side end on an arc about the far bottom edge."""
        p = self.pt["pinch"]
        pos = self.scene.tile_pose(tile)[:3]
        hinge = np.array([pos[0] + 0.015, pos[1], 0.0])
        r = 0.030 - p["grip_in_m"]
        angles = np.deg2rad(np.arange(0, p["end_deg"] + 0.1, p["step_deg"]))
        last = None
        for sign in (1, -1):
            rotation = gripper_frame(-Z, sign * Y)
            q = self.scene.data.ctrl[self.arm.aids].copy()
            path = []
            try:
                for th in angles:
                    along = np.array([-np.cos(th), 0, np.sin(th)])
                    normal = np.array([np.sin(th), 0, np.cos(th)])
                    site = hinge + r * along + p["site_height_m"] * normal + sign * p["site_offset_m"] * Y
                    q = self.arm.inverse(site, rotation, seed=q, tolerance=0.003)
                    path.append(q.copy())
                start_site = hinge + r * np.array([-1, 0, 0]) + sign * p["site_offset_m"] * Y
                above = self.arm.inverse(start_site + [0, 0, 0.055], rotation, seed=path[0], tolerance=0.003)
                top = self.arm.inverse(hinge + [0, 0, 0.075], rotation, seed=path[-1], tolerance=0.004)
                break
            except ValueError as exc:
                last = exc
        else:
            raise TurnFailed(f"flip arc unreachable: {last}")
        self.caption = "Robot: flip the tile up toward itself (far edge stays on the table)"
        above[-1] = p["opening_rad"]
        self.pins_on(True)
        monitor.move("approach the robot-side end", above, 1.0)
        grip = path[0].copy()
        grip[-1] = p["opening_rad"]
        monitor.move("lower", grip, 0.6)
        grip[-1] = p["close_rad"]
        monitor.move("pinch the long sides", grip, 0.4)
        for k, q in enumerate(path[1:], 1):
            q = q.copy()
            q[-1] = p["close_rad"]
            monitor.move(f"lift the near end ({round(np.rad2deg(angles[k]))} deg)", q, p["step_s"])
        q = path[-1].copy()
        q[-1] = p["opening_rad"]
        monitor.move("release", q, 0.35)
        monitor.settle(0.25)
        top[-1] = p["opening_rad"]
        monitor.move("retreat", top, 0.6)
        self.pins_on(False)
        monitor.settle(0.3)
        ax = self.axes(tile)
        return {"face_toward_robot": float(-ax[0, 2]), "glyph_up": float(ax[2, 1]),
                "stood_at_m": self.scene.tile_pose(tile)[:3].tolist()}

    def draw_flip_read(self, tile, label, grasp_key):
        monitor, _ = self.wall_draw(tile, label, grasp_key)
        self.mark(f"drew {label}")
        self.caption = "Robot: lay it face down on its own side"
        sx, sy = self.pt["stand_xy_m"]
        upright_glyph = self.lay_flat(tile, monitor, [sx - 0.022, sy], FLAT_FOR_FLIP, "lay flat")
        self.mark("laid face down at the flip spot")
        flip = self.flip_toward_robot(tile, monitor)
        ok = flip["face_toward_robot"] > 0.97 and abs(flip["glyph_up"]) > 0.97
        self.finish(f"{label}: flip up facing the robot", tile, monitor, ok,
                    laid_glyph_toward_robot=upright_glyph, **flip)
        self.mark("standing, facing the robot")
        self.caption = "Robot: D435i reads the tile (only the robot can see its face)"
        readout = camera_readout(self.scene, self.rig, self.scene.tile_pose(tile).copy(), 17, self.out, self.writer)
        self.report.setdefault("reads", []).append({"tile_type": self.identities[tile], "readout": readout})
        self.hold(f"D435i reads {self.identities[tile]}", 1.0)
        return monitor

    def expose_flower(self, tile, monitor):
        self.caption = f"Robot: {self.identities[tile]} is a flower: tip it face up"
        tip_discard(self.scene, self.arm, tile, self.park, self.turn["flower_tip"], monitor, park_after=False)
        ax = self.axes(tile)
        self.finish("flower tipped face up", tile, monitor, ax[2, 2] > 0.98)
        monitor, _ = self.flat_pick(tile, "flower", f"Robot: move flower {self.identities[tile]} to the flower area")
        goal = self.pt["flower_xy_m"]
        pose = [*goal, 0.0072, *np.roll(face_up(0).as_quat(), 1)]
        placement = {**self.pt["flat_place"], "center_m": [*goal, 0.0095]}
        rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        for turn in (0.0, np.pi):
            try:
                place_held(self.scene, self.arm, tile, self.park, placement, monitor,
                           tile_rotation=Rotation.from_euler("z", turn).as_matrix() @ rotation, park_after=False)
                break
            except ValueError:
                continue
        pos = self.scene.tile_pose(tile)[:3]
        error = float(np.linalg.norm(pos[:2] - np.asarray(goal)))
        self.finish("flower to exposed area", tile, monitor, error < 0.006 and self.axes(tile)[2, 2] > 0.98,
                    position_error_mm=1000 * error)
        self.mark("flower exposed")

    def run(self, opponents=True):
        s = self.scene
        try:
            self.hold("start: upright hand, faces toward the robot", 1.5)
            start = s.data.time
            self.mark("start")
            slot = self.settings["robot_discard_slot"]
            slot_pose = s.tile_pose(self.hand[slot]).copy()
            tile = self.wall[0]
            monitor = self.draw_flip_read(tile, "head", "wall_grasp")
            if self.identities[tile].endswith("f"):
                self.expose_flower(tile, monitor)
                tile = self.wall[-1]
                monitor = self.draw_flip_read(tile, "tail (flower replacement)", "tail_grasp")
            self.hand[17] = tile  # standing at the flip spot
            self.discard(slot)
            self.mark("discarded")
            self.close_gap(slot, slot_pose)
            self.mark("new tile in the gap, parked")
            self.report["robot_turn_seconds"] = float(s.data.time - start)
            self.hold(f"robot turn complete in {s.data.time - start:.1f} s (simulated)", 1.5)
            if opponents:
                for seat, xy in ((1, [0.080, -0.125]), (2, [0.115, -0.036]), (3, [0.126, 0.140])):
                    self.opponent_turn(seat, xy)
                self.hold("round complete", 2.0)
            self.report["success"] = True
        except (TurnFailed, ValueError, RuntimeError) as exc:
            import traceback

            self.report["error"] = str(exc)
            self.report["traceback"] = traceback.format_exc(limit=6)
            print(self.report["traceback"], flush=True)
            self.hold(f"stopped: {exc}", 2.0)
        finally:
            self.report["timeline"] = self.timeline
            if self.writer is not None:
                self.writer.release()
            for camera, name, size in (
                ("turn_view", "final_view", (1600, 1200)),
                ("top_down", "final_top_down", (1600, 1400)),
                ("seat2_view", "final_seat2_view", (1600, 1200)),
            ):
                cv2.imwrite(str(self.out / f"{name}.png"), cv2.cvtColor(s.rgb(camera, *size), cv2.COLOR_RGB2BGR))
            self.report["simulation_seconds"] = float(s.data.time)
            (self.out / "result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
            s.close()
        return self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lack_taiwanese_pivot"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--no-opponents", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = PivotTurn(args.output_dir, args.video).run(not args.no_opponents)
    print(json.dumps({k: report.get(k) for k in ("success", "error", "robot_turn_seconds", "timeline")}, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
