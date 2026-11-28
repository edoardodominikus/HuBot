"""Option A robot turn: concealed (face-down) hand with a peek camera.

The SO-101 wrist cannot hold a tile with its face toward the robot, so the
upright hand needed a stand-up and two regrips per draw (and showed the face to
the table). Here the robot hand lies face down like a wall stack instead:

  1. draw the head tile (top-down grip on its ends, face stays down)
  2. hold it over the peek camera in the tabletop: only the robot sees the face
  3. flower? stand and tip it face up (the rules require showing it), then draw
     the tail replacement and peek again
  4. lay the new tile face down in spare slot 17
  5. discard: pick the slot tile, stand and tip it face up at the discard spot
  6. slide the new tile from slot 17 into the gap (one flat pick and place)
The arm parks once, at the end. Opponents are scripted as before.

    MUJOCO_GL=egl PYTHONPATH=src:. python -m demos.lack_taiwanese_concealed --video
"""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demos.lack_setup import camera_toward
from demos.lack_taiwanese import face_up
from demos.lack_taiwanese_turn import VIDEO_SIZE, TaiwaneseTurn, TurnFailed
from demos.lack_wall_turn import OperationMonitor, place_held, stand_wall_tile, tip_discard
from xlerobot_mahjong.scene import ROOT

INSET = (400, 300)


class ConcealedTurn(TaiwaneseTurn):
    def __init__(self, out, video):
        settings = yaml.safe_load((ROOT / "configs/lack_taiwanese.yaml").read_text())
        settings["hand_style"] = "concealed"
        self.peeking = False
        super().__init__(out, video, settings, video_name="concealed_turn.mp4")
        self.ct = self.settings["concealed_turn"]
        self.turn["flat_grasp"] = self.ct["flat_grasp"]
        self.turn["flat_grasp_rev"] = {**self.ct["flat_grasp"], "close_sign": -1}
        self.timeline = []

    def extra_cameras(self, cfg):
        # What the far player (seat 2) sees from their chair.
        cfg["camera_overrides"]["seat2_view"] = camera_toward(
            [0.62, 0.0, 0.36], [-0.10, -0.03, 0.01], 42
        )

    # ---------- video ----------
    def frame(self, stage):
        bgr = super().frame(stage)
        w, h = INSET
        insets = [("seat 2 (opponent) view", "seat2_view")]
        if self.peeking:
            insets.insert(0, ("robot peek camera (private)", "peek_cam"))
        y = 60
        for title, camera in insets:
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

    # ---------- motions ----------
    def carry(self, tile, monitor, center, stage, seconds=1.0):
        """Move the held tile (orientation kept) so its centre reaches `center`."""
        tool, held = self.arm.get_end_effector_pose()
        offset = held.T @ (self.scene.tile_pose(tile)[:3] - tool)
        seed = self.scene.data.ctrl[self.arm.aids].copy()
        q = self.arm.inverse(np.asarray(center) - held @ offset, held, seed=seed, tolerance=0.006)
        q[-1] = seed[-1]
        monitor.move(stage, q, seconds)

    def peek(self, tile, monitor):
        self.caption = "Robot: peek at the drawn tile, face down over its own camera"
        # No extra motion: the camera looks up at the tile where the lift left it.
        self.peeking = True
        monitor.settle(0.05)
        image = self.scene.rgb("peek_cam", 640, 480)
        name = f"peek_{len(self.report.setdefault('peeks', []))}_{self.identities[tile]}.png"
        cv2.imwrite(str(self.out / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        self.report["peeks"].append(
            {"tile_type": self.identities[tile], "image": name, "face_down_alignment": float(-axes[2, 2])}
        )
        self.hold(f"peek camera sees {self.identities[tile]}", 1.2)
        self.peeking = False
        self.mark(f"peeked {self.identities[tile]}")

    def place_flat(self, tile, monitor, slot_pose, stage, face_up=False):
        base = Rotation.from_quat(np.roll(slot_pose[3:], -1))
        placement = {**self.ct["flat_place"], "center_m": [*slot_pose[:2], 0.0095]}
        last = None
        # A face-down tile looks the same turned end for end; use whichever the
        # wrist reaches. Face-up tiles go glyph-top away from the robot first.
        for turn in (0, np.pi):
            rotation = (Rotation.from_euler("z", turn) * base).as_matrix()
            try:
                place_held(self.scene, self.arm, tile, self.park, placement, monitor, tile_rotation=rotation, park_after=False)
                break
            except ValueError as exc:
                last = exc
        else:
            raise TurnFailed(f"{stage}: placement unreachable ({last})")
        pos = self.scene.tile_pose(tile)[:3]
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        error = float(np.linalg.norm(pos[:2] - np.asarray(slot_pose[:2])))
        squareness = float(abs(axes[0, 1]))  # tile length along X like its neighbours
        flat = axes[2, 2] > 0.98 if face_up else axes[2, 2] < -0.98
        ok = error < 0.005 and flat and squareness > 0.98
        return self.finish(stage, tile, monitor, ok, position_error_mm=1000 * error, row_alignment=squareness)

    def turn_face_up(self, tile, monitor, flip, tip, goal, stage, what):
        """Stand the tile on its edge and tip it face up at the turning station
        (the one spot where the right arm can do this reliably), then move it
        flat to `goal` with one top-down pick and place."""
        stand_wall_tile(self.scene, self.arm, tile, flip, monitor)
        stood = self.scene.tile_pose(tile)[:3].tolist()
        tip_discard(self.scene, self.arm, tile, self.park, tip, monitor, park_after=False)
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        self.finish(f"{stage}: tipped face up at the turning station", tile, monitor,
                    axes[2, 2] > 0.98, stood_at_m=stood)
        monitor, _ = self.flat_pick(tile, "turning station",
                                    caption=f"Robot: move the face-up {what} to its place")
        pose = [*goal, 0.0072, *np.roll(face_up(0).as_quat(), 1)]
        return self.place_flat(tile, monitor, pose, stage, face_up=True)

    def flat_pick(self, tile, label, caption=None):
        """Top-down pick of a flat tile, jaws on its two short ends. The jaws are
        asymmetric, so try both ways round (an unreachable try never moves)."""
        try:
            return self.wall_draw(tile, label, "flat_grasp", caption)
        except TurnFailed as exc:
            if "ik_failed" not in str(exc):
                raise
            self.report["operations"].pop()
            return self.wall_draw(tile, label, "flat_grasp_rev", caption)

    def draw_and_peek(self, tile, label, grasp_key):
        monitor, grasp = self.wall_draw(tile, label, grasp_key)
        self.mark(f"drew {label}")
        self.peek(tile, monitor)
        return monitor

    def run(self, opponents=True):
        s = self.scene
        try:
            self.hold("start: robot hand lies face down (concealed)", 1.5)
            start = s.data.time
            self.mark("start")
            slot = self.settings["robot_discard_slot"]
            slot_pose = s.tile_pose(self.hand[slot]).copy()
            spare = np.array(s.config["spare_slot_pose"])
            tile = self.wall[0]
            monitor = self.draw_and_peek(tile, "head", "wall_grasp")
            if self.identities[tile].endswith("f"):
                self.caption = f"Robot: flower {self.identities[tile]} must be shown -> tip face up"
                self.turn_face_up(
                    tile, monitor, self.turn["flower_flip"], self.turn["flower_tip"],
                    self.ct["flower_xy_m"], "flower to exposed area", "flower",
                )
                self.mark("flower exposed")
                tile = self.wall[-1]
                monitor = self.draw_and_peek(tile, "tail (flower replacement)", "tail_grasp")
            self.caption = f"Robot: lay {self.identities[tile]} face down in slot 17"
            self.place_flat(tile, monitor, spare, "new tile face down into slot 17")
            self.hand[17] = tile
            self.mark("new tile in slot 17")

            out = self.hand.pop(slot)
            self.caption = f"Robot: discard {self.identities[out]} from slot {slot} (shown face up)"
            monitor, _ = self.flat_pick(out, f"hand slot {slot}")
            self.turn_face_up(
                out, monitor, self.ct["discard_flip"], self.ct["discard_tip"],
                self.settings["robot_discard_xy"], f"discard slot {slot}", "discard",
            )
            self.mark(f"discarded {self.identities[out]}")

            new = self.hand.pop(17)
            self.caption = f"Robot: slide {self.identities[new]} from slot 17 into slot {slot}"
            monitor, _ = self.flat_pick(new, "slot 17")
            self.place_flat(new, monitor, slot_pose, f"close gap: slot 17 -> slot {slot}")
            self.hand[slot] = new
            monitor.move("park", self.park, 1.0)
            self.mark("parked, robot turn done")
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
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lack_taiwanese_concealed"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--no-opponents", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = ConcealedTurn(args.output_dir, args.video).run(not args.no_opponents)
    print(json.dumps({k: report.get(k) for k in ("success", "error", "robot_turn_seconds", "timeline")}, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
