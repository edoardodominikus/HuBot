"""A sequential, simulated HuBot turn with an overhead detector and a public event log."""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demos.game_state import confirm
from demos.lack_setup import camera_toward
from demos.lack_taiwanese_turn import TaiwaneseTurn
from demos.lack_wall_turn import OperationMonitor, place_held
from demos.left_arm_round import (
    FLAT_FOR_FLIP,
    ROOT,
    WIN_TILE,
    TurnFailed,
    left_settings,
)
from demos.two_arm_round import TwoArmRound
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.practice_strategy import can_hu, rank_discards
from xlerobot_mahjong.yolo import YoloPerception

DRAW = [-0.035, -0.150]
BUFFER = [-0.060, -0.040]
W, H = 960, 720
AUX_CAMERAS = {
    "operator": "turn_view",
    "left_wrist": "left_wrist_cam",
    "right_wrist": "right_wrist_cam",
}


def repack_slots(slots, discarded_slot):
    """Fill a verified discard gap with the standing draw in slot 17."""
    drawn = slots.pop(17)
    if discarded_slot != 17:
        slots[discarded_slot] = drawn


def atomic_write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class LiveTable(TwoArmRound):
    def __init__(self, out, detector, *, staged=False):
        cfg = left_settings()
        cfg.update(
            head_top="7z",
            head_sequence=["8m", "2z", "5p", "9s", "4z", "6m", "2s", WIN_TILE],
            seed=145,
            reserve_wall=True,
        )
        super().__init__(out, False, settings=cfg)
        # The inherited visualisation parks before applying the right joint limits.
        # Initialize this fixture at a park inside the simulated arm's reviewed range.
        right = self.arms["right"]
        self.right_park = np.clip(
            self.right_park, right.limits[:, 0] + 0.04, right.limits[:, 1] - 0.04
        )
        self.scene.data.qpos[right.qadr] = self.right_park
        self.scene.data.qvel[right.dadr] = 0
        self.scene.data.ctrl[right.aids] = self.right_park
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.scene.step(0.3)
        # Separate the flip jaws from the last occupied rack slot on subsequent draws.
        self.spot[1] += 0.005
        self.staged = staged
        self.detector = detector
        self.slot_faces = dict(enumerate(cfg["robot_hand"], 1))
        start = GameEvent(
            "start",
            1,
            EventType.HAND_STARTED,
            0,
            robot_seat=0,
            robot_hand=tuple(cfg["robot_hand"]),
        )
        self.tracker = GameStateTracker.replay([start])
        self.active = None
        self.permission = None
        self.actions = set()
        self.buffer_turn = None
        self.task = "Opening deal"
        self.status = "running"
        self.turn_number = 0
        self.ranked = []
        self.selected = None
        self.frame_number = 0
        self.event_number = 0
        self.saved_event = 0
        (self.out / "history").mkdir()
        self.last_frame = 0.0
        self.started = time.monotonic()
        self.previous_frame = None
        self.report["decisions"] = []
        self.log_game(start)
        # Both the operator overlay and the simulator use the same public layout.
        self.discard_targets = [
            [self.settings["robot_discard_xy"], [0.040, 0.100]],
            [[0.126, -0.140], [0.160, -0.140]],
            [[0.115, 0.036], [0.149, 0.036]],
            [[0.080, 0.125], [0.114, 0.125]],
        ]
        atomic_write(
            self.out / "table_zones.json", json.dumps(self.table_zones()).encode()
        )

    def table_zones(self):
        """Project the marked playing areas, independently of observed tile faces."""
        rack = [p["pose"][:2] for p in self.placements if p["zone"] == "robot_hand"]
        rack.append(self.scene.config["spare_slot_pose"][:2])
        regions = [
            ("hand", 0, rack),
            *(
                ("discard", seat, positions)
                for seat, positions in enumerate(self.discard_targets)
            ),
        ]
        result = {}
        for camera in ("rgbd", "top_down", "turn_view"):
            calibration = CameraCalibration.from_mujoco(
                self.scene.model, self.scene.data, camera, W, H
            )
            outlines = []
            for kind, seat, points in regions:
                xmin, ymin = np.min(points, axis=0) - [0.018, 0.014]
                xmax, ymax = np.max(points, axis=0) + [0.018, 0.014]
                if kind == "hand":
                    xmax += (
                        0.025  # Space occupied by the same hand after it tips face up.
                    )
                corners = [
                    [x, y, 0.014]
                    for x, y in ((xmin, ymin), (xmin, ymax), (xmax, ymax), (xmax, ymin))
                ]
                pixels = calibration.world_to_pixel(corners).round(1).tolist()
                outlines.append(dict(kind=kind, seat=seat, pixels=pixels))
            result[camera] = outlines
        return result

    def extra_cameras(self, cfg):
        super().extra_cameras(cfg)
        cfg["camera_overrides"]["draw_reader"] = camera_toward(
            [-0.167, 0.213, 0.065], [-0.067, 0.213, 0.015], 52
        )

        # The helper deals from a separate stock. Keep the nine scripted draws
        # away from the draw slot and buffer used by the two arms.
        placements = []
        for p in cfg["player_placements"]:
            if p["zone"] == "wall" and p["chain_index"] < 9:
                p["pose"] = [
                    0.188,
                    -0.145 + 0.035 * p["chain_index"],
                    0.0072,
                    0,
                    1,
                    0,
                    0,
                ]
            elif p["zone"] not in ("robot_hand", "other_hand"):
                continue
            placements.append(p)
        cfg.update(
            count=len(placements),
            player_placements=placements,
            tile_poses=[p["pose"] for p in placements],
            tile_identities=[p["tile_type"] for p in placements],
        )

    def event(self, kind, detail):
        self.event_number += 1
        item = dict(
            n=self.event_number,
            t=round(time.monotonic() - self.started, 3),
            state_version=self.tracker.snapshot().sequence,
            type=kind,
            output=detail,
        )
        with (self.out / "events.jsonl").open("a") as stream:
            print(json.dumps(item), file=stream)

    def log_game(self, event):
        self.event("tracker_event", asdict(event))
        with (self.out / "game.jsonl").open("a") as stream:
            print(json.dumps(asdict(event)), file=stream)

    def commit(self, kind, seat, face=None, source=None):
        event = confirm(self.tracker, kind, seat, face, source)
        self.log_game(event)
        return event

    def stage(self, arm, task, required_phase=None, *, requires_buffer=False):
        if arm:
            snapshot = self.tracker.snapshot()
            peer = "right" if arm == "left" else "left"
            park = self.right_park if peer == "right" else self.park
            error = float(
                np.max(np.abs(self.arms[peer].get_joint_positions()[:5] - park[:5]))
            )
            action_id = f"{snapshot.sequence}/{arm}/{task}"
            reasons = []
            if (
                snapshot.current_seat != snapshot.robot_seat
                or snapshot.phase != required_phase
            ):
                reasons.append("Tracker seat or phase does not permit the task")
            if error > 0.061:
                reasons.append(f"{peer} arm is away from park")
            if requires_buffer and self.buffer_turn != self.turn_number:
                reasons.append("Buffer observation is missing for this turn")
            if action_id in self.actions:
                reasons.append("Duplicate task for this game event")
            self.permission = dict(
                action_id=action_id,
                arm=arm,
                task=task,
                permitted=not reasons,
                authorized_by=self.tracker.event_history()[-1].event_id,
                peer=peer,
                peer_park_error_rad=round(error, 4),
                reasons=reasons,
            )
            self.event(
                "motion_blocked" if reasons else "motion_authorized", self.permission
            )
            if reasons:
                raise TurnFailed(", ".join(reasons))
            self.actions.add(action_id)
        elif self.status != "blocked":
            self.permission = None
        self.active, self.task = arm, task
        self.event(
            "allocation" if arm else "phase",
            dict(arm=arm, task=task, seat=self.tracker.snapshot().current_seat),
        )

    def capture(self, stage):
        if hasattr(self, "last_frame") and time.monotonic() - self.last_frame >= 0.35:
            self.frame(stage)

    def frame(self, stage, camera="rgbd"):
        start = time.monotonic()
        rgb = self.scene.rgb(camera, W, H)
        detected = self.detector.observe(rgb)
        self.frame_number += 1
        rgb = self.detector.annotated_rgb()
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        atomic_write(self.out / "overhead.jpg", jpg.tobytes())
        for name, source in AUX_CAMERAS.items():
            view = self.scene.rgb(source, W, H)
            ok, aux = cv2.imencode(".jpg", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError(f"Cannot encode {source}")
            atomic_write(self.out / f"{name}.jpg", aux.tobytes())
        snapshot = self.tracker.snapshot()
        arms = {
            side: dict(
                measured=arm.get_joint_positions().round(3).tolist(),
                commanded=self.scene.data.ctrl[arm.aids].round(3).tolist(),
                tip=arm.get_end_effector_pose()[0].round(3).tolist(),
            )
            for side, arm in self.arms.items()
        }
        now = time.monotonic()
        state = dict(
            mode="staged tile movements" if self.staged else "simulated contact",
            status=self.status,
            task=self.task,
            stage=stage,
            active=self.active,
            arms=arms,
            permission=self.permission,
            buffer_verified=self.buffer_turn == self.turn_number
            and self.turn_number > 0,
            game=asdict(snapshot),
            slots=self.slot_faces,
            ranked=self.ranked,
            selected=self.selected,
            turn=self.turn_number,
            sim_s=round(self.scene.data.time, 2),
            wall_time=time.time(),
            views=list(AUX_CAMERAS),
            camera=camera,
            frame=self.frame_number,
            latency_ms=round((now - start) * 1000),
            fps=round(1 / (now - self.previous_frame), 2)
            if self.previous_frame
            else None,
            detections=[asdict(d) for d in detected],
        )
        atomic_write(self.out / "state.json", json.dumps(state).encode())
        if self.saved_event != self.event_number:
            saved = self.out / "history" / str(self.event_number)
            atomic_write(saved.with_suffix(".jpg"), jpg.tobytes())
            atomic_write(saved.with_suffix(".json"), json.dumps(state).encode())
            self.saved_event = self.event_number
        self.previous_frame = now
        self.last_frame = now
        return detected

    def observe_slot(self, xy, camera, z, expected=None, empty=False):
        votes = []
        for _ in range(3):
            self.scene.step(0.035)
            detections = self.frame("Checking camera evidence", camera)
            cal = CameraCalibration.from_mujoco(
                self.scene.model, self.scene.data, camera, W, H
            )
            cx, cy = cal.world_to_pixel([[*xy, z]])[0]
            faces = [
                d.tile_type
                for d in detections
                if d.confidence >= 0.4
                and d.box[0] - 2 <= cx <= d.box[2] + 2
                and d.box[1] - 2 <= cy <= d.box[3] + 2
            ]
            votes.append(
                faces[0] if len(faces) == 1 else ("empty" if not faces else "ambiguous")
            )
        winner, count = Counter(votes).most_common(1)[0]
        ok = count >= 2 and (
            winner == "empty"
            if empty
            else winner not in ("empty", "ambiguous")
            and (expected is None or expected == winner)
        )
        self.event(
            "verification",
            dict(camera=camera, votes=votes, expected=expected, passed=ok),
        )
        if not ok:
            raise TurnFailed(
                f"{self.task}: camera votes {votes}, expected {expected or ('empty' if empty else 'one face')}"
            )
        return winner

    def verify_transfer(self):
        # Back faces have no YOLO identity. The overhead depth image still sees
        # their physical height above the calibrated tabletop at each station.
        camera = "top_down"
        cal = CameraCalibration.from_mujoco(
            self.scene.model, self.scene.data, camera, W, H
        )
        locations = [
            [x + dx, y + dy, 0.014]
            for x, y in (DRAW, BUFFER)
            for dx in (-0.003, 0, 0.003)
            for dy in (-0.003, 0, 0.003)
        ]
        px, py = np.rint(cal.world_to_pixel(locations)).astype(int).T
        plane = cal.pixel_to_plane(np.column_stack((px, py)), height=0)
        plane_depth = (
            (plane - cal.world_from_camera[:3, 3]) @ cal.world_from_camera[:3, :3]
        )[:, 2]
        votes = []
        for _ in range(3):
            self.scene.step(0.035)
            heights = (plane_depth - self.scene.depth(camera, W, H)[py, px]).reshape(
                2, 9
            )
            draw_mm, buffer_mm = (np.median(heights, axis=1) * 1000).round(1)
            votes.append(
                dict(
                    draw_mm=float(draw_mm),
                    buffer_mm=float(buffer_mm),
                    passed=bool(abs(draw_mm) < 4 and 8 < buffer_mm < 22),
                )
            )
        passed = sum(row["passed"] for row in votes) >= 2
        self.event(
            "sync",
            dict(
                camera=camera, evidence="depth above table", votes=votes, passed=passed
            ),
        )
        if not passed:
            raise TurnFailed(
                "Overhead depth could not verify an empty draw slot and a tile at the buffer"
            )
        self.buffer_turn = self.turn_number

    def acquire(self, tile):
        self.stage(None, "Helper places the draw")
        self.scene.set_tile_pose(
            tile,
            [*DRAW, 0.0073, *np.roll(Rotation.from_matrix(FLAT_FOR_FLIP).as_quat(), 1)],
        )
        self.scene.step(0.15)
        self.stage("right", "Draw slot to buffer", "awaiting_draw")
        left, park = self.arm, self.park
        self.arm, self.park = self.arms["right"], self.right_park
        try:
            self.turn["draw_slot_grip"] = {
                **self.pt["flat_grasp"],
                "close_sign": 1,
                "tilt_deg": 10,
                "close_axis": 0,
            }
            monitor, _ = TaiwaneseTurn.wall_draw(
                self, tile, "draw slot", "draw_slot_grip"
            )
            base = self.scene.data.body("right_base").xpos[:2]
            source_angle = np.arctan2(*(np.asarray(DRAW) - base)[::-1])
            buffer_angle = np.arctan2(*(np.asarray(BUFFER) - base)[::-1])
            rotation = (
                Rotation.from_euler("z", buffer_angle - source_angle).as_matrix()
                @ FLAT_FOR_FLIP
            )
            place_held(
                self.scene,
                self.arm,
                tile,
                self.park,
                {
                    **self.pt["flat_place"],
                    "center_m": [*BUFFER, 0.009],
                    "above_m": 0.040,
                },
                monitor,
                tile_rotation=rotation,
            )
            pos = self.scene.tile_pose(tile)
            ok = (
                np.linalg.norm(pos[:2] - BUFFER) < 0.015
                and not (
                    monitor.arm_arm_steps
                    or monitor.arm_table_steps
                    or monitor.limit_steps
                )
                and monitor.max_drift < 0.002
            )
            self.event(
                "buffer_check",
                dict(
                    source="simulated pose and contacts",
                    passed=bool(ok),
                    xy=pos[:2].tolist(),
                    **monitor.metrics(),
                ),
            )
            if not ok:
                raise TurnFailed("Right placement failed the buffer or contact check")
        finally:
            self.arm, self.park = left, park
        self.verify_transfer()
        self.stage(
            "left", "Fetch, flip and park", "awaiting_draw", requires_buffer=True
        )
        self.turn["buffer_grip"] = {
            **self.pt["flat_grasp"],
            "close_axis": 0,
            "tilt_deg": 10,
            "approach_m": 0.083,
        }
        monitor, _ = TaiwaneseTurn.wall_draw(self, tile, "buffer", "buffer_grip")
        self.lay_flat(tile, monitor, self.spot, FLAT_FOR_FLIP, "flip station")
        flip = self.flip_toward_robot(tile, monitor)
        self.event("flip_check", dict(**flip, **monitor.metrics()))
        self.finish(
            "flip",
            tile,
            monitor,
            flip["face_toward_robot"] > 0.97 and abs(flip["glyph_up"]) > 0.97,
        )
        monitor.move("park", self.park, 1.2)

    def reveal(self):
        for side, slots in [
            (
                "left",
                [s for s in sorted(self.hand, reverse=True) if s not in (10, 11, 12)],
            ),
            ("right", [12, 11, 10]),
        ]:
            self.stage(side, "Reveal winning hand", "ended")
            arm = self.arms[side]
            park = self.park if side == "left" else self.right_park
            for slot in slots:
                tile = self.hand[slot]
                if self.axes(tile)[2, 2] > 0.95:
                    continue
                monitor = OperationMonitor(self.scene, arm, tile, self.capture)
                q = self.scene.data.ctrl[arm.aids].copy()
                path, _ = (
                    self.push_path(tile, q)
                    if side == "left"
                    else self.push_path_for(side, tile, q, park)
                )
                for label, target in zip(
                    ("approach", "lower", "push", "lift"), path, strict=True
                ):
                    monitor.move(label, target, 0.8)
                self.event(
                    "reveal_slot",
                    dict(
                        arm=side,
                        slot=slot,
                        face_up=float(self.axes(tile)[2, 2]),
                        **monitor.metrics(),
                    ),
                )
                if (
                    monitor.arm_arm_steps
                    or monitor.arm_table_steps
                    or monitor.limit_steps
                ):
                    raise TurnFailed(
                        f"{side} reveal failed contact or limit checks at slot {slot}"
                    )
            arm.move_joints(park, 1.2)
        if any(self.axes(tile)[2, 2] < 0.95 for tile in self.hand.values()):
            raise TurnFailed("Winning hand confirmed, reveal incomplete")

    def check_discard(self, target, decision):
        self.selected = decision
        self.event("selected_discard", decision)
        if not self.staged:
            # The tipping primitive ends directly above the new discard.
            tile = self.hand_before_discard[decision["slot"]]
            monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
            monitor.move("Park clear of discard camera", self.park, 1.2)
            self.finish("park clear of discard", tile, monitor, True)
        self.stage(None, "Verify new discard")
        face = self.observe_slot(target, "top_down", 0.014, decision["discard"])
        if decision["slot"] != 17:
            self.stage("left", "Close rack gap", "awaiting_discard")
        return face

    def play(self):
        positions = {s: self.scene.tile_pose(t).copy() for s, t in self.hand.items()}
        positions[17] = np.array(self.scene.config["spare_slot_pose"])
        for turn in range(1, 4):
            print(f"progress {turn}/3", flush=True)
            self.turn_number = turn
            tile = self.wall[0]
            if self.staged:
                self.wall.pop(0)
                self.stage("right", "Stage draw at buffer", "awaiting_draw")
                self.scene.set_tile_pose(tile, [*BUFFER, 0.0072, 0, 1, 0, 0])
                self.frame("Staged buffer transfer")
                self.verify_transfer()
                self.stage(
                    "left", "Stage standing draw", "awaiting_draw", requires_buffer=True
                )
                self.scene.set_tile_pose(tile, [*self.spot, 0.0152, *positions[17][3:]])
            else:
                self.acquire(tile)
            self.stage(None, "Verify standing draw")
            face = self.observe_slot(
                self.spot if self.staged else self.spot + [0.027, -0.004],
                "draw_reader",
                0.016,
            )
            self.commit(EventType.DRAW_CONFIRMED, 0, face)
            self.stage("left", "Insert in slot 17", "awaiting_discard")
            self.hand[17] = tile
            if self.staged:
                self.scene.set_tile_pose(tile, positions[17])
            else:
                self.close_gap(17, positions[17])
            self.slot_faces[17] = face
            snap = self.tracker.snapshot()
            if can_hu(snap):
                self.commit(EventType.HU_CONFIRMED, 0, source=snap.last_draw.event_id)
                if self.staged:
                    for side in ("left", "right"):
                        self.stage(side, "Stage winning hand reveal", "ended")
                        for slot, instance in self.hand.items():
                            if (slot in (10, 11, 12)) == (side == "right"):
                                self.scene.set_tile_pose(
                                    instance, [*positions[slot][:2], 0.0072, 1, 0, 0, 0]
                                )
                        self.frame("Staged reveal")
                else:
                    self.reveal()
                return
            if turn == 3:
                raise TurnFailed(
                    "The final draw in the three turn fixture did not complete the hand"
                )
            target = self.discard_targets[0][turn - 1]
            self.stage(None, "Check empty discard position")
            self.observe_slot(target, "top_down", 0.014, empty=True)
            self.ranked = rank_discards(snap, list(self.slot_faces.values()))
            self.event("decision", dict(ranked=self.ranked))
            self.selected = None
            self.stage("left", "Discard from rack", "awaiting_discard")
            if self.staged:
                face = self.ranked[0]["tile"]
                slot = next(s for s, f in self.slot_faces.items() if f == face)
                instance = self.hand[slot]
                self.scene.set_tile_pose(instance, [*target, 0.0072, 1, 0, 0, 0])
                decision = dict(slot=slot, discard=face)
                self.check_discard(target, decision)
                if slot != 17:
                    self.scene.set_tile_pose(tile, positions[slot])
                    self.hand[slot] = tile
                del self.hand[17]
            else:
                self.hand_before_discard = self.hand.copy()
                self.play_upright_discard(
                    tile,
                    snap,
                    lambda _event, _face: self.check_discard(
                        target, self.report["decision"]
                    ),
                    lambda name: None,
                    target,
                    positions,
                    slot_faces=self.slot_faces,
                )
                decision = self.report["decision"]
            slot = decision["slot"]
            discard = self.commit(EventType.DISCARD_CONFIRMED, 0, decision["discard"])
            repack_slots(self.slot_faces, slot)
            if Counter(self.slot_faces.values()) != Counter(
                self.tracker.snapshot().robot_hand
            ):
                raise TurnFailed(
                    "Confirmed hand and physical rack disagree after the discard"
                )
            self.commit(EventType.NO_CLAIM_CONFIRMED, 0, source=discard.event_id)
            self.stage(None, "Scripted opponent turns")
            for seat in range(1, 4):
                target_xy = self.discard_targets[seat][turn - 1]
                self.opponent_turn(seat, target_xy)
                self.commit(EventType.DRAW_CONFIRMED, seat)
                face = self.observe_slot(target_xy, "top_down", 0.014)
                discard = self.commit(EventType.DISCARD_CONFIRMED, seat, face)
                if can_hu(self.tracker.snapshot()):
                    self.commit(EventType.HU_CONFIRMED, 0, source=discard.event_id)
                    raise TurnFailed(
                        "Win on an opponent discard needs a claimed tile reveal"
                    )
                self.commit(EventType.NO_CLAIM_CONFIRMED, seat, source=discard.event_id)
        raise TurnFailed("Script ended before Hu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Test perception and rules with scripted tile movements",
    )
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    detector = YoloPerception(
        ROOT / "projects/vision/weights/hubot_with_real3_1280.pt",
        "0",
        0.4,
        1280,
        agnostic_nms=True,
    )
    table = LiveTable(args.run, detector, staged=args.staged)
    try:
        table.frame("Starting")
        table.play()
        table.status = "complete"
        table.stage(None, "Hand complete")
    except Exception as error:
        table.status = "blocked"
        table.stage(None, str(error))
        raise
    finally:
        try:
            table.frame(table.task)
        finally:
            table.scene.close()


if __name__ == "__main__":
    main()
