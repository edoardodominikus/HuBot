"""Play an upright LACK practice hand with contact-verified robot claim motion."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demos.game_state import confirm
from demos.lack_taiwanese import face_up
from demos.lack_taiwanese_turn import VIDEO_FPS, TurnFailed
from demos.lack_wall_turn import OperationMonitor
from demos.left_arm_round import LeftRound, left_settings
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.manipulation import MujocoRobotBackend, TileState
from xlerobot_mahjong.practice_strategy import can_hu, choose_response, rank_discards

RIGHT_OPENING_SLOT = 12
RIGHT_DISCARD_PUSH_M = 0.030


def contact_fixture():
    settings = left_settings()
    settings.update(
        seed=867,
        reserve_wall=True,
        middle_slot_regrip=True,
        head_top="4m",
        head_sequence=["7z"],
        tail_top="9m",
        robot_hand="1p 2p 3p 4p 5p 6p 1s 1z 2s 3s 7s 8s 9s 5z 1z 7z".split(),
        opponent_hand_slots={
            1: {RIGHT_OPENING_SLOT: "1z"},
            2: {1: "5z", 2: "5z", 3: "5z", 6: "5s"},
            3: {1: "4s", 2: "6s", 7: "8s"},
        },
    )
    return settings


class FaceUpPlacement(MujocoRobotBackend):
    """Keep the same pair of tile edges between the jaws from pickup to release."""

    def __init__(self, scene, source, xy, *, side):
        super().__init__(scene, side=side)
        self.source_rotation = Rotation.from_quat(np.roll(source[3:], -1)).as_matrix()
        self.target_xy = xy
        self.config["grasp_site_height"] = 0.0085

    def grasp_pose(self, position, half_width=None):
        placing = np.allclose(position[:2], self.target_xy)
        rotation = face_up(0).as_matrix() if placing else self.source_rotation
        close = self.sign * rotation[:, self.axis].copy()
        close[2] = 0
        close /= np.linalg.norm(close)
        down = np.array([0, 0, -1])
        width = self.scene.config["tile_size"][self.axis] / 2
        # Measured jaw offsets for release across the narrow or long edge.
        release_offset = (0.015, 0.020)[self.axis]
        jaw_offset = release_offset if placing else 0.020
        site = np.array(position) + (jaw_offset - width) * close
        # Open just above the neighbouring tile tops so neither jaw sweeps a meld tile.
        clearance = 0.019 if placing else 0.0
        site[2] = self.config["grasp_site_height"] + clearance
        return site, np.column_stack((down, np.cross(close, down), close))


class ContactClaimRound(LeftRound):
    def extra_cameras(self, cfg):
        table_rgba = cfg["table_rgba"]
        super().extra_cameras(cfg)
        cfg["table_rgba"] = table_rgba

    def create_scene(self, cfg):
        # This dealt test hand starts one slot closer to the left arm so the
        # reachable end slot can supply the physical middle regrip after Pong.
        for placement in cfg["player_placements"]:
            if placement["zone"] == "robot_hand":
                placement["slot"] += 1
                placement["pose"][1] += 0.023
        return super().create_scene(cfg)

    def _hands(self, seat):
        return {
            p["slot"]: tile
            for tile, p in enumerate(self.placements)
            if p["zone"] == "other_hand" and p["seat"] == seat
        }

    def _carry_player_tile(self, tile, pose, caption):
        self.caption = caption
        self.kinematic_move(tile, pose, "scripted table move")
        self.report["scripted_transfers"].append(
            {
                "tile_id": tile,
                "action": caption,
            }
        )

    def _tip_discard_at_slot(self, slot):
        tile = self.hand[slot]
        self.caption = f"Robot: tip {self.identities[tile]} face up from slot {slot}"
        monitor = OperationMonitor(self.scene, self.arm, tile, self.capture)
        self.tip(tile, None, monitor, "tip discard")
        self.finish(
            f"tip discard from slot {slot}", tile, monitor, self.axes(tile)[2, 2] > 0.98
        )
        del self.hand[slot]
        self.caption = f"Robot: carry {self.identities[tile]} to the discard area"
        self._transfer_face_up(tile, (0.020, 0.144), "discard_transfer", side="left")
        self.placements[tile]["zone"] = "discard"

    def _flat(self, seat, xy):
        return np.r_[xy, 0.0072, np.roll(face_up(seat).as_quat(), 1)]

    def _player_draw(self, tracker, seat, *, replacement=False):
        tile = self.wall.pop(-1 if replacement else 0)
        hand = self._hands(seat)
        last, previous = (self.scene.tile_pose(hand[i]) for i in (16, 15))
        spare = np.r_[2 * last[:3] - previous[:3], last[3:]]
        self._carry_player_tile(
            tile,
            spare,
            f"Seat {seat} draws {'the Kong replacement' if replacement else 'a wall tile'}",
        )
        kind = (
            EventType.REPLACEMENT_DRAW_CONFIRMED
            if replacement
            else EventType.DRAW_CONFIRMED
        )
        confirm(tracker, kind, seat)
        return tile

    def _push_right_discard(self, tile, start):
        """Tip toward the table around the lower edge, with a short forward slide."""
        self.caption = "Seat 1 pushes East just outside the right-hand rack"
        half_length, half_thickness = np.asarray(self.scene.config["tile_size"][1:]) / 2
        slide = RIGHT_DISCARD_PUSH_M - half_length - half_thickness
        pivot = np.array([start[0], start[1] + half_thickness, 0.0002])
        offset = np.array([0, half_length, half_thickness])
        frames = round(0.5 * VIDEO_FPS)
        for frame in range(1, frames + 1):
            fraction = frame / frames
            progress = fraction**2 * (3 - 2 * fraction)
            tilt = Rotation.from_euler("x", (1 - progress) * np.pi / 2)
            center = pivot + tilt.apply(offset) + [0, slide * progress, 0]
            self.scene.set_tile_pose(tile, np.r_[center, np.roll(tilt.as_quat(), 1)])
            if self.writer is not None:
                self.writer.write(self.frame("short push toward the table"))
        self.report["opening_discard"] = {
            "seat": 1,
            "tile_id": tile,
            "from_m": start[:3].tolist(),
            "to_m": center.tolist(),
        }

    def _player_discard(self, tracker, seat, slot, pose=None, drawn=None):
        tile = self._hands(seat)[slot]
        gap = self.scene.tile_pose(tile)
        if pose is None:
            self._push_right_discard(tile, gap)
        else:
            self._carry_player_tile(
                tile, pose, f"Seat {seat} places {self.identities[tile]} face up"
            )
        self.placements[tile]["zone"] = "discard"
        if drawn is not None:
            self._carry_player_tile(drawn, gap, f"Seat {seat} fills the gap")
            self.placements[drawn].update(zone="other_hand", seat=seat, slot=slot)
        event = confirm(
            tracker, EventType.DISCARD_CONFIRMED, seat, self.identities[tile]
        )
        return tile, event

    def _player_claim(self, tracker, discard, source_tile, seat, kind, slots, targets):
        hand = self._hands(seat)
        tiles = [source_tile, *(hand[slot] for slot in slots)]
        if kind == EventType.CHI_CONFIRMED:
            tiles.sort(key=lambda tile: self.identities[tile])
        for tile, xy in zip(tiles, targets, strict=True):
            self._carry_player_tile(
                tile,
                self._flat(seat, xy),
                f"Seat {seat} exposes {kind.name.split('_')[0]}",
            )
            self.placements[tile]["zone"] = "meld"
        confirm(
            tracker,
            kind,
            seat,
            source=discard.event_id,
            meld_tiles=tuple(self.identities[tile] for tile in tiles),
        )
        action = (
            "draws a replacement"
            if kind == EventType.KONG_CONFIRMED
            else "discards next"
        )
        self.hold(f"seat {seat} {action}", 2)

    def _place_in_pong_row(self, tile, xy, *, side="left"):
        self.caption = (
            "Robot: right arm picks up the East from seat 1's discard"
            if side == "right"
            else "Robot: place East face up in the Pong row"
        )
        self._transfer_face_up(tile, xy, "pong_transfers", side=side)
        self.placements[tile]["zone"] = "meld"

    def _transfer_face_up(self, tile, xy, report_key, *, side):
        pose = self.scene.tile_pose(tile)
        backend = FaceUpPlacement(self.scene, pose, xy, side=side)
        backend.arm.limits[:] = self.arms[side].limits
        park = (
            self.scene.data.ctrl[backend.arm.aids].copy()
            if side == "right"
            else self.park
        )
        concealed_bodies = [
            self.scene.model.body(f"tile_{concealed}").id
            for concealed in self.hand.values()
        ]
        min_upright = 1.0

        def record_transfer():
            nonlocal min_upright
            # The tile's glyph-up axis must stay close to vertical.
            min_upright = min(
                min_upright,
                float(self.scene.data.xmat[concealed_bodies, 7].min()),
            )
            self.capture("grip and place")

        backend.record_frame = record_transfer
        target = [*xy, 0.0072]
        state = TileState(tile, pose[:3], pose[3:])
        for axis, sign in ((1, 1), (1, -1), (0, 1), (0, -1)):
            backend.axis, backend.sign = axis, sign
            if backend.can_pick_place(state, target):
                break
        else:
            raise TurnFailed(f"No reachable face-up placement for tile {tile} at {xy}")
        result = backend.pick_place(state, target)
        self.report.setdefault(report_key, []).append(result)
        if not (result["grasp_success"] and result["placement_success"]) or (
            result["forbidden_collision_steps"] or result["joint_limit_violation_steps"]
        ):
            raise TurnFailed(f"Face-up placement failed: {result}")
        backend.arm.move_joints(park, 1.2)
        result["min_concealed_upright_alignment"] = min_upright
        if min_upright < 0.95:
            raise TurnFailed("Face-up transfer tipped a tile in the concealed hand")

    def _check_pong_row(self, tiles, targets):
        poses = np.array([self.scene.tile_pose(tile) for tile in tiles])
        errors = np.linalg.norm(poses[:, :2] - targets, axis=1)
        angles = (
            face_up(0).inv() * Rotation.from_quat(np.roll(poses[:, 3:], -1, axis=1))
        ).magnitude()
        if max(errors) > 0.003 or max(angles) > np.deg2rad(5):
            raise TurnFailed(
                f"Pong row missed alignment: {errors * 1000} mm, {np.rad2deg(angles)} degrees"
            )
        self.report["pong_row"] = {
            "tile_ids": tiles,
            "centers_m": poses[:, :3].tolist(),
            "max_yaw_or_tilt_deg": float(np.rad2deg(max(angles))),
        }

    def run_contact_hand(self):
        self.upright_preview = True
        self.report["scripted_transfers"] = []
        tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    1,
                    robot_seat=0,
                    robot_hand=tuple(
                        self.identities[tile] for tile in self.hand.values()
                    ),
                )
            ]
        )
        slot_poses = {
            slot: self.scene.tile_pose(tile) for slot, tile in self.hand.items()
        }
        try:
            self.caption = "Dealt practice hand on the dual-arm IKEA LACK"
            self.hold("seat 1 starts", 2)
            self.phase = "player draw and discard"
            draw = self._player_draw(tracker, 1)
            claimed, discard = self._player_discard(
                tracker,
                1,
                RIGHT_OPENING_SLOT,
                drawn=draw,
            )
            self.caption = "Seat 1's East stays beside the right-hand rack"
            self.hold("robot checks for a claim", 1)
            response = choose_response(tracker.snapshot())
            if response.action != "pong":
                raise TurnFailed(
                    f"The shared strategy chose {response.action} instead of Pong"
                )
            self.report["robot_response"] = asdict(response)
            self.phase = "robot claims Pong"
            self.caption = "Seat 0 calls Pong on seat 1's East"
            self.hold("two Easts in the upright hand", 1.5)
            plan = [(9, (0.036, 0.120)), (16, (-0.005, 0.147))]
            needed = Counter(response.meld_tiles)
            needed[self.identities[claimed]] -= 1
            if Counter(self.identities[self.hand[slot]] for slot, _ in plan) != +needed:
                raise TurnFailed(
                    "The rack cannot supply the chosen Pong from the tested slots"
                )
            pong = []
            # Place the ends first. The last grip releases across the length of
            # the incoming tile, so the opening jaws clear both neighbours.
            # Leave room between the meld and the rack for the moving jaw.
            targets = [(-0.181, y) for y in (-0.016, 0.038, 0.011)]
            for slot, goal in plan:
                tile = self.hand[slot]
                self.discard(slot, goal, meld="Pong")
                self._place_in_pong_row(tile, targets[len(pong)])
                pong.append(tile)
            self._place_in_pong_row(claimed, targets[2], side="right")
            pong.append(claimed)
            self._check_pong_row(pong, targets)
            confirm(
                tracker,
                EventType.PONG_CONFIRMED,
                0,
                source=discard.event_id,
                meld_tiles=response.meld_tiles,
            )
            self.caption = (
                "Seat 0 claimed Pong. Three Easts are face up beside the rack"
            )
            self.hold("seat 0 discards next", 3)

            self.phase = "robot discards and fills the gap"
            face = rank_discards(
                tracker.snapshot(), list(tracker.snapshot().robot_hand)
            )[0]["tile"]
            slot = next(
                slot
                for slot, tile in self.hand.items()
                if self.identities[tile] == face
            )
            thrown = self.hand[slot]
            self._tip_discard_at_slot(slot)
            discard = confirm(tracker, EventType.DISCARD_CONFIRMED, 0, face)
            self.refill_middle_slot(slot_poses[9])
            if sorted(self.hand) != list(range(2, 15)) or Counter(
                self.identities[tile] for tile in self.hand.values()
            ) != Counter(tracker.snapshot().robot_hand):
                raise TurnFailed(
                    "The compressed upright rack disagrees with the tracker"
                )
            self.report["rack_gap_closed"] = True
            self.hold("The row is packed and the surviving tiles are upright", 1)

            self.phase = "seat 2 claims Kong"
            self._player_claim(
                tracker,
                discard,
                thrown,
                2,
                EventType.KONG_CONFIRMED,
                (1, 2, 3),
                [(0.126, y) for y in (-0.065, -0.041, -0.017, 0.007)],
            )
            draw = self._player_draw(tracker, 2, replacement=True)
            tile, discard = self._player_discard(
                tracker, 2, 6, self._flat(2, [0.095, 0.030]), draw
            )
            self.phase = "seat 3 claims Chi"
            self._player_claim(
                tracker,
                discard,
                tile,
                3,
                EventType.CHI_CONFIRMED,
                (1, 2),
                [(x, 0.139) for x in (0.091, 0.115, 0.139)],
            )
            _, discard = self._player_discard(
                tracker, 3, 7, self._flat(3, [0.098, 0.100])
            )
            confirm(tracker, EventType.NO_CLAIM_CONFIRMED, 3, source=discard.event_id)

            self.phase = "robot draws and wins"
            drawn = self.wall[0]
            self.turn["lower_wall_grasp"] = {
                **self.pt["flat_grasp"],
                "height_m": 0.0085,
                "close_sign": -1,
            }
            self.report["lower_wall_draw"] = {
                "tile_id": drawn,
                "stack_level": self.placements[drawn]["level"],
                "pickup_position_m": self.scene.tile_pose(drawn)[:3].tolist(),
            }
            self.draw_flip_read(
                drawn, "lower tile at the live wall end", "lower_wall_grasp"
            )
            self.hand[17] = drawn
            self.close_gap(17, slot_poses[17])
            draw = confirm(tracker, EventType.DRAW_CONFIRMED, 0, self.identities[drawn])
            if not can_hu(tracker.snapshot()):
                raise TurnFailed("The final physical draw did not complete Hu")
            confirm(tracker, EventType.HU_CONFIRMED, 0, source=draw.event_id)
            self.hu(drawn, already_in_row=True)
            self._check_pong_row(pong, targets)
            self.report["success"] = True
        except (ValueError, RuntimeError) as exc:
            self.report["error"] = str(exc)
        finally:
            if self.writer is not None:
                self.writer.release()
            self.scene.close()
        self.report["events"] = [asdict(event) for event in tracker.event_history()]
        self.report["final_phase"] = tracker.snapshot().phase
        (self.out / "result.json").write_text(
            json.dumps(self.report, indent=2, default=float) + "\n"
        )
        return self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/contact_claim_round")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixture = ContactClaimRound(
        args.output_dir, args.video, "upright_round.mp4", settings=contact_fixture()
    )
    report = fixture.run_contact_hand()
    print(
        json.dumps({"success": report["success"], "error": report.get("error")}),
        flush=True,
    )
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
