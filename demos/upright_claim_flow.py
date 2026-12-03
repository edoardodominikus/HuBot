"""Script the other seats of the upright-arm hand and observe their claims."""

from collections import Counter
from dataclasses import asdict

import cv2
import numpy as np

from demos.lack_taiwanese import face_up
from demos.lack_taiwanese_turn import VIDEO_SIZE, TurnFailed
from xlerobot_mahjong.claim_observation import ClaimObserver, TableZone
from xlerobot_mahjong.game_state import EventType, Phase
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.tile_faces import OverheadFaceReader
from xlerobot_mahjong.yolo import YoloPerception

OPPONENT_HAND_SLOTS = {
    1: {1: "5z", 2: "5z", 3: "5z", 5: "3m", 6: "1s"},
    2: {1: "2m", 2: "4m", 3: "6z", 4: "6z", 7: "7p", 8: "1z", 9: "8m", 10: "9m"},
    3: {5: "6z", 6: "2s", 7: "5z", 8: "3z"},
}


class UprightClaimFlow:
    """The fixture drives tile motion. Only RGB observations confirm claims."""

    def __init__(self, turn, discard_targets, weights=None, *, player_view=False):
        self.turn = turn
        self.scene = turn.scene
        self.show_table = False
        self.status = ""
        self.latest_detections = ()
        self.camera = "upright_row" if player_view else "claim_overhead"
        self.rivers = {
            0: discard_targets[0],
            1: ([0.011, -0.132], [0.042, -0.132], [0.073, -0.132]),
            2: ([0.126, -0.061], [0.126, -0.028], [0.126, 0.005], [0.126, 0.038]),
            3: ([0.007, 0.150], [0.037, 0.150], [0.069, 0.150], [0.101, 0.150]),
        }
        self.slots = {1: (5, 6, None), 2: (7, 8, 9, 10), 3: (5, 6, 7, 8)}
        self.used_river_slots = Counter()
        self.meld_targets = {
            EventType.CHI_CONFIRMED: (
                2,
                (1, 2),
                [(0.080, y) for y in (-0.044, -0.015, 0.014)],
            ),
            EventType.PONG_CONFIRMED: (
                2,
                (3, 4),
                [(0.041, y) for y in (-0.044, -0.015, 0.014)],
            ),
            EventType.KONG_CONFIRMED: (
                1,
                (1, 2, 3),
                [(x, -0.083) for x in (-0.004, 0.025, 0.054, 0.083)],
            ),
        }
        self.claim_plan = {
            (1, "3m"): EventType.CHI_CONFIRMED,
            (3, "6z"): EventType.PONG_CONFIRMED,
            (3, "5z"): EventType.KONG_CONFIRMED,
        }
        calibration = CameraCalibration.from_mujoco(
            self.scene.model, self.scene.data, "claim_overhead", *VIDEO_SIZE
        )
        self.thickness = self.scene.config["tile_size"][2]
        self.flat_z = self.thickness / 2 + 0.0002
        self.rectification = None
        self.image_from_rectified = None
        if player_view:
            player_camera = CameraCalibration.from_mujoco(
                self.scene.model, self.scene.data, self.camera, *VIDEO_SIZE
            )
            # Correct the perspective of the visible tile faces on the tabletop plane.
            points = [
                [x, y, self.thickness] for x in (-0.18, 0.18) for y in (-0.18, 0.18)
            ]
            source = player_camera.world_to_pixel(points).astype(np.float32)
            target = calibration.world_to_pixel(points).astype(np.float32)
            self.rectification = cv2.getPerspectiveTransform(source, target)
            self.image_from_rectified = cv2.getPerspectiveTransform(target, source)
        groups = {0: [(-0.064, 0.127)], 1: [], 2: [], 3: [(-0.053, 0.147)]}
        for seat, _, targets in self.meld_targets.values():
            groups[seat].extend(targets)
        zones = []
        for kind, locations in (("discard", self.rivers), ("meld", groups)):
            for seat, spots in locations.items():
                margin = 0.013 if seat == 0 and kind == "discard" else 0.011
                for x, y in spots:
                    pixels = calibration.world_to_pixel(
                        [
                            [x - margin, y - margin, self.thickness],
                            [x + margin, y + margin, self.thickness],
                        ]
                    )
                    zones.append(
                        TableZone(
                            seat, kind, (*pixels.min(axis=0), *pixels.max(axis=0))
                        )
                    )
        self.observer = ClaimObserver(zones)
        if weights is None:
            distance = calibration.world_from_camera[2, 3] - self.thickness
            self.detector = OverheadFaceReader(
                calibration.intrinsic[0, 0] / distance, self.scene.config
            )
        else:
            self.detector = YoloPerception(
                weights,
                device="cpu",
                confidence=0.45,
                image_size=1280,
                agnostic_nms=True,
            )
        turn.report["camera_claims"] = []
        turn.report["claim_detector"] = (
            "overhead_templates" if weights is None else "yolo"
        )
        turn.report["claim_camera"] = self.camera
        turn.report["rectified_tile_plane"] = player_view

    def _hand(self, seat):
        return {
            p["slot"]: tile
            for tile, p in enumerate(self.turn.placements)
            if p["zone"] == "other_hand" and p["seat"] == seat
        }

    def _flat_pose(self, seat, xy):
        return [*xy, self.flat_z, *np.roll(face_up(seat).as_quat(), 1)]

    def opponent_action(self, state, confirm):
        seat = state.current_seat
        at = self.used_river_slots[seat]
        if at >= len(self.slots[seat]):
            raise TurnFailed(
                f"The claim fixture used all scripted discard slots for seat {seat}"
            )
        slot = self.slots[seat][at]
        hand = self._hand(seat)
        drawn = None
        self.show_table = True
        self.latest_detections = ()
        try:
            if state.phase != Phase.AWAITING_DISCARD:
                replacement = state.phase == Phase.AWAITING_REPLACEMENT_DRAW
                kind = (
                    EventType.REPLACEMENT_DRAW_CONFIRMED
                    if replacement
                    else EventType.DRAW_CONFIRMED
                )
                drawn = self.turn.wall.pop(-1 if replacement else 0)
                last = self.scene.tile_pose(hand[max(hand)])
                direction = (
                    self.scene.tile_pose(hand[15])[:3]
                    - self.scene.tile_pose(hand[14])[:3]
                )
                spare = [*(last[:3] + direction), *last[3:]]
                self.turn.caption = f"Seat {seat} draws {'a Kong replacement' if replacement else 'from the wall'}"
                self.status = f"Seat {seat}'s turn | robot waits"
                self.turn.kinematic_move(drawn, spare, "draw")
                confirm(kind, seat=seat)
            tile = drawn if slot is None else hand[slot]
            self.turn.caption = f"Seat {seat} discards {self.turn.identities[tile]}"
            self.used_river_slots[seat] += 1
            gap = self.scene.tile_pose(tile)
            self.turn.kinematic_move(
                tile, self._flat_pose(seat, self.rivers[seat][at]), "discard"
            )
            self.turn.placements[tile]["zone"] = "discard"
            if drawn is not None and drawn != tile:
                self.turn.kinematic_move(drawn, gap, "fill the hand")
                self.turn.placements[drawn].update(
                    zone="other_hand", seat=seat, slot=slot
                )
            confirm(EventType.DISCARD_CONFIRMED, self.turn.identities[tile], seat=seat)
            self.turn.hold("discard on the table", 0.3)
        finally:
            self.show_table = False
        return tile

    def resolve(self, tracker, discarded_tile):
        state = tracker.snapshot()
        source = state.last_discard
        expected = self.claim_plan.get((source.seat, source.tile_type))
        if expected is None:
            return False
        seat, slots, targets = self.meld_targets[expected]
        hand = self._hand(seat)
        self.show_table = True
        self.status = "Robot waits | checking the table for a claim"
        try:
            for _ in range(3):
                self.observe(state)
            discard_detections = self.latest_detections
            self.turn.caption = (
                f"Seat {seat} takes seat {source.seat}'s discard silently"
            )
            self.turn.hold("waiting for a claim", 0.6)
            tiles = [discarded_tile, *(hand[slot] for slot in slots)]
            if expected == EventType.CHI_CONFIRMED:
                tiles.sort(key=lambda tile: self.turn.identities[tile])
            self.latest_detections = ()
            for tile, target in zip(tiles, targets, strict=True):
                self.turn.kinematic_move(
                    tile, self._flat_pose(seat, target), "expose the tiles", seconds=0.5
                )
                self.turn.placements[tile]["zone"] = "meld"
            candidate = None
            for _ in range(3):
                candidate = self.observe(state)
            self.turn.report["camera_claims"].append(
                {
                    "discard": asdict(source),
                    "before": [asdict(detection) for detection in discard_detections],
                    "after": [
                        asdict(detection) for detection in self.latest_detections
                    ],
                    "confirmed": asdict(candidate) if candidate is not None else None,
                }
            )
            expected_tiles = tuple(sorted(self.turn.identities[tile] for tile in tiles))
            if (
                candidate is None
                or candidate.event_type != expected
                or candidate.seat != seat
                or candidate.meld_tiles != expected_tiles
            ):
                raise TurnFailed(f"The camera did not verify seat {seat}'s {expected}")
            tracker.apply_event(candidate)
            kind = expected.value.removesuffix("_CONFIRMED").title()
            action = (
                "draws a replacement"
                if expected == EventType.KONG_CONFIRMED
                else "discards next"
            )
            self.turn.caption = f"Camera: {kind} confirmed for seat {seat}"
            self.status = f"Seat {seat} {action} | robot waits"
            print(f"Camera confirmed {kind}. Seat {seat} {action}.", flush=True)
            self.turn.hold("camera verified", 2)
        finally:
            self.show_table = False
            self.latest_detections = ()
        return True

    def observe(self, state):
        frame = self.scene.rgb(self.camera, *VIDEO_SIZE)
        if self.rectification is not None:
            frame = cv2.warpPerspective(frame, self.rectification, VIDEO_SIZE)
        self.latest_detections = tuple(self.detector.observe(frame))
        return self.observer.observe(state, self.latest_detections, confidence=0.45)

    def frame(self, stage):
        image = cv2.cvtColor(
            self.scene.rgb(self.camera, *VIDEO_SIZE), cv2.COLOR_RGB2BGR
        )
        for detection in self.latest_detections:
            x1, y1, x2, y2 = map(round, detection.box)
            if any(
                zone.contains((x1 + x2) / 2, (y1 + y2) / 2)
                for zone in self.observer.zones
            ):
                corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
                if self.image_from_rectified is not None:
                    corners = cv2.perspectiveTransform(
                        corners, self.image_from_rectified
                    )
                corners = np.rint(corners[0]).astype(np.int32)
                cv2.polylines(image, [corners], True, (80, 225, 130), 2)
                cv2.putText(
                    image,
                    detection.tile_type,
                    (int(corners[:, 0].min()), int(corners[:, 1].max()) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (80, 225, 130),
                    2,
                    cv2.LINE_AA,
                )
        cv2.rectangle(image, (0, 0), (VIDEO_SIZE[0], 48), (22, 22, 22), -1)
        cv2.putText(
            image,
            f"{self.turn.caption}  |  {stage}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (0, VIDEO_SIZE[1] - 40), VIDEO_SIZE, (22, 22, 22), -1)
        cv2.putText(
            image,
            self.status,
            (16, VIDEO_SIZE[1] - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (150, 234, 182),
            2,
            cv2.LINE_AA,
        )
        return image
