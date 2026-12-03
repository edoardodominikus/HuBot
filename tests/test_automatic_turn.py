from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from demos.game_state import OPENING_HAND, replay_log
from demos.playing_turn import fixture, run_turn
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker
from xlerobot_mahjong.manipulation import MujocoRobotBackend
from xlerobot_mahjong.practice_strategy import can_hu, rank_discards


class AutomaticTurnTests(TestCase):
    def test_automatic_discard_is_verified_and_replayable(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            report = run_turn(auto=True, render=False, output_dir=directory)
            replayed = replay_log(Path(directory) / "auto" / "events.jsonl").snapshot()
        self.assertTrue(report["success"], report.get("error"))
        self.assertFalse(report["self_draw_hu"])
        self.assertEqual(report["decision"]["discard"], "7s")
        self.assertEqual(
            [row["phase"] for row in report["operations"]],
            ["draw", "discard", "insert_drawn_tile"],
        )
        self.assertTrue(all(op["placement_success"] for op in report["operations"]))
        self.assertTrue(report["replay_matches"])
        self.assertEqual(len(replayed.robot_hand), 16)
        self.assertEqual(replayed.last_discard.tile_type, "7s")

    def test_self_draw_hu_stops_before_selecting_or_moving_a_discard(self):
        config, settings = fixture()
        # This 16-tile hand waits on the second 5p at the fixture's draw station.
        config["tile_identities"] = ["1m", "7s", "5p", *OPENING_HAND[1:13], "8s", "5p"]
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(StringIO()),
            patch("demos.playing_turn.fixture", return_value=(config, settings)),
        ):
            report = run_turn(auto=True, render=False, output_dir=directory)
        self.assertTrue(report["success"], report.get("error"))
        self.assertEqual(report["outcome"], "self_draw_hu")
        self.assertEqual([row["phase"] for row in report["operations"]], ["draw"])
        self.assertEqual(report["game_state"]["phase"], "ended")
        self.assertEqual(report["game_state"]["win"]["seat"], 0)

    def test_failed_placement_leaves_discard_unconfirmed(self):
        successful_pick_place = MujocoRobotBackend.pick_place

        def fail_discard(backend, tile, target):
            if target[1] == -0.075:
                return {
                    "grasp_success": True,
                    "placement_success": False,
                    "forbidden_collision_steps": 0,
                    "joint_limit_violation_steps": 0,
                }
            return successful_pick_place(backend, tile, target)

        with (
            TemporaryDirectory() as directory,
            redirect_stdout(StringIO()),
            patch.object(MujocoRobotBackend, "pick_place", fail_discard),
        ):
            report = run_turn(auto=True, render=False, output_dir=directory)
        self.assertFalse(report["success"])
        self.assertEqual(report["game_state"]["phase"], "awaiting_discard")
        self.assertEqual(len(report["game_state"]["robot_hand"]), 17)
        self.assertEqual(report["game_state"]["discards"][0], ())

    def test_opponent_discard_can_complete_the_robots_hand(self):
        ready_hand = (*OPENING_HAND[:-1], "5p")
        tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    1,
                    robot_seat=0,
                    robot_hand=ready_hand,
                ),
                GameEvent("draw", 2, EventType.DRAW_CONFIRMED, 1),
                GameEvent("discard", 3, EventType.DISCARD_CONFIRMED, 1, "5p"),
            ]
        )
        self.assertTrue(can_hu(tracker.snapshot()))
        self.assertEqual(tracker.snapshot().robot_hand, ready_hand)

    def test_ranking_counts_public_discards_as_known_tiles(self):
        ready_hand = (*OPENING_HAND[:-1], "5p")
        tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    3,
                    robot_seat=0,
                    robot_hand=ready_hand,
                ),
                GameEvent("human-draw", 2, EventType.DRAW_CONFIRMED, 3),
                GameEvent("human-discard", 3, EventType.DISCARD_CONFIRMED, 3, "5p"),
                GameEvent(
                    "pass",
                    4,
                    EventType.NO_CLAIM_CONFIRMED,
                    3,
                    source_event_id="human-discard",
                ),
                GameEvent("robot-draw", 5, EventType.DRAW_CONFIRMED, 0, "7z"),
            ]
        )
        self.assertEqual(
            rank_discards(tracker.snapshot(), ["7z"]),
            [{"tile": "7z", "shanten": 0, "unseen_improving": 2}],
        )
