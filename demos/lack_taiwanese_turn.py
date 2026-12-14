"""One Taiwanese robot turn on the LACK table, then three scripted opponents.

Robot (right arm, physical contact throughout):
  1. draw the top tile at the wall head
  2. it is a flower: stand it up, tip it face up into the flower area, then
     draw the replacement from the wall tail
  3. stand the drawn tile up, regrip twice so it faces the robot, and place it
     upright in the spare slot 17
  4. discard the chosen hand slot face up
  5. move the new tile from slot 17 into the gap, so the hand is compact again
Opponents (scripted, tiles moved kinematically): draw from the head, discard a
hand tile, close their own gap.

    MUJOCO_GL=egl PYTHONPATH=src:. python -m demos.lack_taiwanese_turn --video
"""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demos.lack_setup import camera_toward
from demos.lack_taiwanese import face_up, taiwanese_fixture
from demos.lack_upright_grip import lift_with_contact, try_grasp
from demos.lack_wall_turn import (
    OperationMonitor,
    camera_readout,
    place_held,
    reveal_in_hand,
    stand_wall_tile,
    tip_discard,
    top_down,
)
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import ROOT, Scene

VIDEO_SIZE = (1280, 720)
VIDEO_FPS = 24


class TurnFailed(RuntimeError):
    pass


class TaiwaneseTurn:
    def __init__(self, out, video, settings=None, video_name="taiwanese_turn.mp4"):
        import yaml

        self.rig = yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
        cfg = taiwanese_fixture(settings, rig=self.rig)
        self.extra_cameras(cfg)
        cfg["camera_overrides"]["turn_view"] = camera_toward(
            [0.10, -0.66, 0.58], [-0.045, -0.075, 0.02], 40
        )
        self.settings = cfg["taiwanese"]
        self.turn = self.settings["turn"]
        self.scene = self.create_scene(cfg)
        self.arms = {s: ArmController(self.scene, s) for s in ("left", "right")}
        self.arm = self.arms[self.turn["arm"]]
        self.out = out
        self.placements = cfg["player_placements"]
        self.identities = cfg["tile_identities"]
        self.hold_steps = round(0.2 / self.scene.model.opt.timestep)
        self.writer = None
        self.next_frame = 0.0
        self.caption = "both arms parked"
        self.report = {"operations": [], "success": False}
        if video:
            self.writer = cv2.VideoWriter(
                str(out / video_name),
                cv2.VideoWriter_fourcc(*"mp4v"),
                VIDEO_FPS,
                VIDEO_SIZE,
            )
        s = self.scene
        s.step(0.35)
        park = np.array(cfg["camera_park_joints"])
        self.arms["left"].move_joints(park, 1.5)
        park[0] *= -1
        self.arms["right"].move_joints(park, 1.5)
        s.step(0.25)
        self.park = s.data.ctrl[self.arm.aids].copy()
        # Live bookkeeping: hand slots -> tile ids, wall chain order.
        self.hand = {p["slot"]: i for i, p in enumerate(self.placements) if p["zone"] == "robot_hand"}
        wall = sorted(
            (p["chain_index"], i) for i, p in enumerate(self.placements) if p["zone"] == "wall"
        )
        self.wall = [i for _, i in wall]
        self.next_frame = s.data.time

    def extra_cameras(self, cfg):
        pass

    def create_scene(self, cfg):
        return Scene(cfg, arms=2)

    # ---------- video ----------
    def frame(self, stage):
        rgb = self.scene.rgb("turn_view", *VIDEO_SIZE)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (VIDEO_SIZE[0], 48), (22, 22, 22), -1)
        cv2.putText(
            bgr, f"{self.caption}   |   {stage}", (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (246, 246, 246), 2, cv2.LINE_AA,
        )
        return bgr

    def capture(self, stage):
        if self.writer is not None and self.scene.data.time >= self.next_frame - 0.0005:
            self.writer.write(self.frame(stage))
            self.next_frame += 1 / VIDEO_FPS

    def hold(self, stage, seconds=1.0):
        if self.writer is None:
            return
        image = self.frame(stage)
        for _ in range(round(seconds * VIDEO_FPS)):
            self.writer.write(image)

    # ---------- checks ----------
    def finish(self, name, tile, monitor, ok, **details):
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        record = {
            "operation": name,
            "tile_id": tile,
            "tile_type": self.identities[tile],
            "final_position_m": self.scene.tile_pose(tile)[:3].tolist(),
            "face_up_alignment": float(axes[2, 2]),
            "upright_alignment": float(axes[2, 1]),
            **details,
            "motion": monitor.metrics(),
        }
        clean = bool(
            monitor.max_drift < 0.002
            and not (monitor.arm_table_steps or monitor.arm_arm_steps or monitor.limit_steps)
        )
        record["success"] = bool(ok and clean)
        self.report["operations"].append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "motion"}), flush=True)
        print("   motion", json.dumps(record["motion"]), flush=True)
        if not record["success"]:
            raise TurnFailed(f"{name} failed its placement or motion checks")
        return record

    # ---------- robot operations ----------
    def wall_draw(self, tile, label, grasp_key="wall_grasp", caption=None):
        self.caption = caption or f"Robot: draw from wall {label}"
        g = self.turn[grasp_key]
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        center = self.scene.tile_pose(tile)[:3]
        radial = center[:2] - self.scene.data.body(self.arm.side + "_base").xpos[:2]
        radial /= np.linalg.norm(radial)
        # Close across the tile's 30 mm length; along the wall the stacks touch.
        length_axis = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)[:, g.get("close_axis", 1)].copy()
        length_axis[2] = 0
        length_axis *= g.get("close_sign", 1) / np.linalg.norm(length_axis)
        tilt = np.deg2rad(g["tilt_deg"])
        forward = np.r_[np.sin(tilt) * radial, -np.cos(tilt)]
        close = length_axis - forward * (length_axis @ forward)
        close /= np.linalg.norm(close)
        rotation = np.column_stack((forward, np.cross(close, forward), close))
        site = center + 0.002 * rotation[:, 2]
        site[2] = g["height_m"]
        grasp = lift_with_contact(
            self.scene, self.arm, tile, site, rotation, g["opening_rad"], self.hold_steps,
            approach_height=g["approach_m"], on_step=monitor.step,
        )
        if not grasp["success"]:
            self.report["operations"].append({"operation": f"draw {label}", "grasp": grasp})
            raise TurnFailed(f"Could not lift the {label} wall tile: {grasp['status']}")
        if tile in self.wall:
            self.wall.remove(tile)
        return monitor, grasp

    def restage(self, tile, monitor):
        """Set the tail tile down where a near-wall draw starts, then regrip it.

        Standing it up straight from the tail would sweep it through the
        neighbouring right-wall stack; from this spot the tuned stand-up applies.
        """
        self.caption = "Robot: set the replacement down to regrip it"
        place_held(self.scene, self.arm, tile, self.park, self.turn["restage_placement"], monitor, park_after=False)
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        if axes[2, 2] > -0.98:
            raise TurnFailed("The replacement tile did not stay face down at the staging spot")
        self.finish("tail tile to staging spot", tile, monitor, True)
        self.wall.append(tile)  # wall_draw removes it again
        return self.wall_draw(tile, "staging spot", "restage_grasp")

    def flower(self, tile, monitor):
        self.caption = f"Robot: flower {self.identities[tile]} -> exposed"
        stand_wall_tile(self.scene, self.arm, tile, self.turn["flower_flip"], monitor)
        stood = self.scene.tile_pose(tile)[:3].tolist()
        tip_discard(self.scene, self.arm, tile, self.park, self.turn["flower_tip"], monitor, park_after=False)
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        return self.finish(
            "flower to exposed area", tile, monitor, axes[2, 2] > 0.98, stood_at_m=stood
        )

    def reveal_to_spare(self, tile, monitor, grasp):
        self.caption = f"Robot: stand {self.identities[tile]} up and add it to the hand"
        spare = np.array(self.scene.config["spare_slot_pose"])
        record = {}
        reveal_in_hand(
            self.scene, self.arm, tile, self.park, self.turn["reveal"], spare,
            self.hold_steps, monitor, record,
        )
        pos = self.scene.tile_pose(tile)[:3]
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        error = float(np.linalg.norm(pos[:2] - spare[:2]))
        ok = error < 0.004 and axes[2, 1] > 0.98 and axes[0, 2] < -0.98
        self.hand[17] = tile
        return self.finish(
            "draw into spare slot 17", tile, monitor, ok, position_error_mm=1000 * error,
            grasp=grasp, regrasps=record,
        )

    def discard(self, slot):
        tile = self.hand.pop(slot)
        self.caption = f"Robot: discard {self.identities[tile]} from slot {slot}"
        g = self.turn["hand_grasp"]
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        grasp = try_grasp(
            self.scene, self.arm, tile, g["sign"], g["height_m"], g["opening_rad"],
            self.hold_steps, g["tilt_deg"], on_step=monitor.step,
        )
        if not grasp["success"]:
            raise TurnFailed(f"Could not lift hand slot {slot}: {grasp['status']}")
        # Stand it squarely facing the robot so it tips into line with the row.
        facing = Rotation.from_quat(np.roll(self.scene.config["spare_slot_pose"][3:], -1)).as_matrix()
        place_held(
            self.scene, self.arm, tile, self.park, self.turn["discard_placement"], monitor,
            park_after=False, tile_rotation=facing if self.turn.get("square_discards", True) else None,
        )
        tip_discard(self.scene, self.arm, tile, self.park, self.turn["discard_tip"], monitor, park_after=False)
        goal = np.array(self.settings["robot_discard_xy"])
        pos = self.scene.tile_pose(tile)[:3]
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        error = float(np.linalg.norm(pos[:2] - goal))
        # Row alignment: glyph-up axis (local y) along +X, like the other robot discards.
        squareness = float(axes[0, 1])
        return self.finish(
            f"discard slot {slot}", tile, monitor, error < 0.015 and axes[2, 2] > 0.98,
            position_error_mm=1000 * error, row_alignment=squareness, grasp=grasp,
        )

    def close_gap(self, slot, slot_pose):
        tile = self.hand.pop(17)
        self.caption = f"Robot: move {self.identities[tile]} from slot 17 into slot {slot}"
        g = self.turn.get("gap_grasp", self.turn["hand_grasp"])
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        grasp = try_grasp(
            self.scene, self.arm, tile, g["sign"], g["height_m"], g["opening_rad"],
            self.hold_steps, g["tilt_deg"], on_step=monitor.step,
        )
        if not grasp["success"]:
            raise TurnFailed(f"Could not lift the new tile from slot 17: {grasp['status']}")
        placement = {**self.turn["slot_placement"], "center_m": [*slot_pose[:2], 0.018]}
        facing = Rotation.from_quat(np.roll(slot_pose[3:], -1)).as_matrix()
        place_held(self.scene, self.arm, tile, self.park, placement, monitor, tile_rotation=facing)
        pos = self.scene.tile_pose(tile)[:3]
        axes = self.scene.data.body(f"tile_{tile}").xmat.reshape(3, 3)
        error = float(np.linalg.norm(pos[:2] - slot_pose[:2]))
        self.hand[slot] = tile
        return self.finish(
            f"close gap: slot 17 -> slot {slot}", tile, monitor,
            error < 0.004 and axes[2, 1] > 0.98 and axes[0, 2] < -0.98,
            position_error_mm=1000 * error, grasp=grasp,
        )

    # ---------- scripted opponents ----------
    def kinematic_move(self, tile, pose, stage, seconds=0.8):
        """Glide a tile to a pose (scripted opponent hands, no robot contact)."""
        s = self.scene
        start = s.tile_pose(tile).copy()
        lift = 0.05
        steps = max(1, round(seconds * VIDEO_FPS))
        r0 = Rotation.from_quat(np.roll(start[3:], -1))
        r1 = Rotation.from_quat(np.roll(np.asarray(pose[3:]), -1))
        from scipy.spatial.transform import Slerp

        slerp = Slerp([0, 1], Rotation.concatenate([r0, r1]))
        for k in range(1, steps + 1):
            t = k / steps
            xyz = (1 - t) * start[:3] + t * np.asarray(pose[:3])
            xyz[2] += lift * np.sin(np.pi * t)
            s.set_tile_pose(tile, [*xyz, *np.roll(slerp(t).as_quat(), 1)])
            mujoco.mj_forward(s.model, s.data)
            if self.writer is not None:
                self.writer.write(self.frame(stage))
        s.set_tile_pose(tile, list(pose))
        mujoco.mj_forward(s.model, s.data)

    def opponent_turn(self, seat, discard_xy):
        s = self.scene
        h = s.config["tile_size"][2]
        hand = sorted(
            (i for i, p in enumerate(self.placements) if p["zone"] == "other_hand" and p.get("seat") == seat),
            key=lambda tile: self.placements[tile]["slot"],
        )
        tile = self.wall.pop(0)
        self.caption = f"Seat {seat} (scripted): draw, discard"
        # Their 17th position, just past their last slot.
        last = s.tile_pose(hand[-1])
        first = s.tile_pose(hand[0])
        step = (last[:3] - first[:3]) / (len(hand) - 1)
        spare = [*(last[:3] + step), *last[3:]]
        self.kinematic_move(tile, spare, f"seat {seat} draws from the wall")
        out = hand[3 + seat]
        gap = s.tile_pose(out).copy()
        self.kinematic_move(
            out, [*discard_xy, h / 2 + 0.0002, *np.roll(face_up(seat).as_quat(), 1)],
            f"seat {seat} discards {self.identities[out]}",
        )
        self.kinematic_move(tile, gap, f"seat {seat} closes its hand")
        self.placements[out] = {**self.placements[out], "zone": "discard"}
        self.placements[tile] = {
            **self.placements[tile], "zone": "other_hand", "seat": seat,
            "slot": self.placements[out]["slot"],
        }
        s.step(0.3)
        self.report["operations"].append(
            {"operation": f"seat {seat} scripted turn", "drew": self.identities[tile], "discarded": self.identities[out]}
        )
        print(f"seat {seat}: drew {self.identities[tile]}, discarded {self.identities[out]}", flush=True)
        return self.identities[out]

    # ---------- whole turn ----------
    def run(self, opponents=True):
        s = self.scene
        try:
            self.hold("start", 1.0)
            slot = self.settings["robot_discard_slot"]
            slot_pose = s.tile_pose(self.hand[slot]).copy()
            tile = self.wall[0]
            monitor, grasp = self.wall_draw(tile, "head")
            if self.identities[tile].endswith("f"):
                self.flower(tile, monitor)
                tile = self.wall[-1]
                monitor, grasp = self.wall_draw(tile, "tail (flower replacement)", "tail_grasp")
                monitor, grasp = self.restage(tile, monitor)
            self.reveal_to_spare(tile, monitor, grasp)
            self.report["rgb_readout"] = camera_readout(
                s, self.rig, s.tile_pose(tile).copy(), 17, self.out, self.writer
            )
            self.discard(slot)
            self.close_gap(slot, slot_pose)
            self.hold("robot turn complete", 1.5)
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
            if self.writer is not None:
                self.writer.release()
            for camera, name in (("turn_view", "final_view"), ("top_down", "final_top_down")):
                cv2.imwrite(str(self.out / f"{name}.png"), cv2.cvtColor(s.rgb(camera, 1600, 1200 if camera == "turn_view" else 1400), cv2.COLOR_RGB2BGR))
            self.report["simulation_seconds"] = float(s.data.time)
            (self.out / "result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
            s.close()
        return self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--robot-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lack_taiwanese_turn"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = TaiwaneseTurn(args.output_dir, args.video).run(opponents=not args.robot_only)
    print("success" if report["success"] else f"FAILED: {report.get('error')}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
