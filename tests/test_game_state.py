from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

from demos.game_state import OPENING_HAND, run_console
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker, Phase


class GameStateTests(TestCase):
    def setUp(self):
        self.start = GameEvent(
            "start",
            1,
            EventType.HAND_STARTED,
            1,
            robot_seat=0,
            robot_hand=OPENING_HAND,
        )
        self.tracker = GameStateTracker.replay([self.start])

    def apply(self, event_type, seat, tile_type=None, source=None):
        sequence = len(self.tracker.event_history()) + 1
        event = GameEvent(
            str(sequence),
            sequence,
            event_type,
            seat,
            tile_type,
            source_event_id=source,
        )
        self.assertTrue(self.tracker.apply_event(event))
        return event

    def assert_rejected(self, event, message):
        snapshot = self.tracker.snapshot()
        history = self.tracker.event_history()
        with self.assertRaisesRegex(ValueError, message):
            self.tracker.apply_event(event)
        self.assertEqual(self.tracker.snapshot(), snapshot)
        self.assertEqual(self.tracker.event_history(), history)

    def test_four_seats_and_replay(self):
        for seat in (1, 2, 3):
            self.apply(EventType.DRAW_CONFIRMED, seat)
            discard = self.apply(EventType.DISCARD_CONFIRMED, seat, "9m")
            self.apply(EventType.NO_CLAIM_CONFIRMED, seat, source=discard.event_id)
        before_draw = self.tracker.snapshot()
        self.assertEqual(before_draw.robot_hand, OPENING_HAND)
        self.assertEqual(before_draw.current_seat, 0)
        self.apply(EventType.DRAW_CONFIRMED, 0, "5p")
        during_turn = self.tracker.snapshot()
        self.assertEqual(len(during_turn.robot_hand), 17)
        self.assertEqual(during_turn.phase, Phase.AWAITING_DISCARD)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 0, "1m")
        self.apply(EventType.NO_CLAIM_CONFIRMED, 0, source=discard.event_id)
        final = self.tracker.snapshot()
        expected = Counter(OPENING_HAND)
        expected.subtract({"1m": 1})
        expected.update({"5p": 1})
        self.assertEqual(Counter(final.robot_hand), +expected)
        self.assertEqual(len(final.robot_hand), 16)
        self.assertEqual(final.current_seat, 1)
        self.assertEqual(final.phase, Phase.AWAITING_DRAW)
        self.assertEqual(
            [pile[0].tile_type for pile in final.discards], ["1m", "9m", "9m", "9m"]
        )
        self.assertEqual(len({pile[0].event_id for pile in final.discards}), 4)
        self.assertEqual(final.last_discard, discard)
        self.assertFalse(self.tracker.apply_event(discard))
        self.assertFalse(self.tracker.apply_event(self.start))
        self.assertEqual(len(self.tracker.event_history()), 13)
        self.assertEqual(
            GameStateTracker.replay(self.tracker.event_history()).snapshot(), final
        )

    def test_turn_order_sequence_and_conflicting_confirmation(self):
        draw = GameEvent("draw", 2, EventType.DRAW_CONFIRMED, 1)
        self.assert_rejected(replace(draw, sequence=3), "Expected sequence 2")
        self.assert_rejected(replace(draw, seat=2), "from seat 1")
        self.assert_rejected(
            replace(draw, event_type=EventType.DISCARD_CONFIRMED, tile_type="1m"),
            "Expected DRAW_CONFIRMED",
        )
        self.assertTrue(self.tracker.apply_event(draw))
        self.assert_rejected(replace(draw, sequence=3), "Conflicting confirmation ID")

    def test_human_draw_is_private_and_discard_requires_a_face(self):
        self.assert_rejected(
            GameEvent("draw", 2, EventType.DRAW_CONFIRMED, 1, "5p"),
            "unknown face",
        )
        self.apply(EventType.DRAW_CONFIRMED, 1)
        self.assert_rejected(
            GameEvent("discard", 3, EventType.DISCARD_CONFIRMED, 1),
            "regular tile face",
        )

    def test_robot_hand_waits_for_a_valid_confirmed_discard(self):
        self.tracker = GameStateTracker.replay([replace(self.start, seat=0)])
        self.assert_rejected(
            GameEvent("draw", 2, EventType.DRAW_CONFIRMED, 0),
            "regular tile face",
        )
        self.apply(EventType.DRAW_CONFIRMED, 0, "5p")
        self.assert_rejected(
            GameEvent("discard", 3, EventType.DISCARD_CONFIRMED, 0, "9s"),
            "absent",
        )
        self.assertEqual(len(self.tracker.snapshot().robot_hand), 17)
        self.assertEqual(self.tracker.snapshot().discards[0], ())
        self.apply(EventType.DISCARD_CONFIRMED, 0, "5p")
        self.assertEqual(self.tracker.snapshot().robot_hand, OPENING_HAND)

    def test_visible_inventory_cannot_contain_five_copies(self):
        hand = ("1m",) * 4 + OPENING_HAND[1:13]
        self.tracker = GameStateTracker.replay([replace(self.start, robot_hand=hand)])
        self.apply(EventType.DRAW_CONFIRMED, 1)
        self.assert_rejected(
            GameEvent("discard", 3, EventType.DISCARD_CONFIRMED, 1, "1m"),
            "More than four known copies",
        )

    def test_next_draw_waits_for_no_claim_on_current_discard(self):
        self.apply(EventType.DRAW_CONFIRMED, 1)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 1, "5p")
        self.assertEqual(self.tracker.snapshot().phase, Phase.AWAITING_RESPONSE)
        self.assert_rejected(
            GameEvent("draw", 4, EventType.DRAW_CONFIRMED, 2), "response"
        )
        no_claim = GameEvent("pass", 4, EventType.NO_CLAIM_CONFIRMED, 1)
        self.assert_rejected(no_claim, "reference")
        self.assert_rejected(replace(no_claim, seat=2), "discarding seat")
        self.assertTrue(
            self.tracker.apply_event(
                replace(no_claim, source_event_id=discard.event_id)
            )
        )
        self.assertEqual(self.tracker.snapshot().current_seat, 2)
        self.apply(EventType.DRAW_CONFIRMED, 2)

    def test_confirmed_hu_on_an_opponent_discard_ends_hand(self):
        self.apply(EventType.DRAW_CONFIRMED, 1)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 1, "5p")
        hu = GameEvent(
            "hu", 4, EventType.HU_CONFIRMED, 0, source_event_id=discard.event_id
        )
        self.assert_rejected(replace(hu, seat=1), "own discard")
        self.assertTrue(self.tracker.apply_event(hu))
        final = self.tracker.snapshot()
        self.assertEqual(final.phase, Phase.ENDED)
        self.assertEqual(final.robot_hand, OPENING_HAND)
        self.assertEqual(final.win, hu)
        self.assertEqual(final.last_discard, discard)
        self.assertFalse(self.tracker.apply_event(hu))
        self.assert_rejected(GameEvent("draw", 5, EventType.DRAW_CONFIRMED, 2), "ended")
        self.assertEqual(
            GameStateTracker.replay(self.tracker.event_history()).snapshot(), final
        )

    def test_robot_self_draw_hu_keeps_the_drawn_tile(self):
        self.tracker = GameStateTracker.replay([replace(self.start, seat=0)])
        draw = self.apply(EventType.DRAW_CONFIRMED, 0, "5p")
        hu = GameEvent(
            "hu", 3, EventType.HU_CONFIRMED, 0, source_event_id=draw.event_id
        )
        self.assert_rejected(replace(hu, seat=1), "drawing seat")
        self.assert_rejected(replace(hu, source_event_id="old-draw"), "reference")
        self.assertTrue(self.tracker.apply_event(hu))
        final = self.tracker.snapshot()
        self.assertEqual(final.phase, Phase.ENDED)
        self.assertEqual(final.robot_hand, (*OPENING_HAND, "5p"))
        self.assertEqual(final.last_draw, draw)
        self.assertEqual(final.win, hu)

    def test_console_keeps_suggestions_and_failed_pushes_out_of_history(self):
        self.tracker = GameStateTracker.replay([replace(self.start, seat=0)])
        check_hu = Mock(side_effect=[False, True])
        choose_discard = Mock(return_value="5p")
        confirmed = []
        commands = [
            "draw 5p",
            "failed",
            "discard 1m",
            "pass",
            "draw",
            "discard 9m",
            "hu 0",
        ]
        with (
            patch("builtins.input", side_effect=commands),
            redirect_stdout(StringIO()) as output,
        ):
            run_console(
                self.tracker,
                check_hu=check_hu,
                choose_discard=choose_discard,
                on_confirmation=confirmed.append,
            )
        robot_draw, response = [call.args[0] for call in check_hu.call_args_list]
        self.assertEqual(len(robot_draw.robot_hand), 17)
        self.assertEqual(response.phase, Phase.AWAITING_RESPONSE)
        self.assertEqual(response.last_discard.tile_type, "9m")
        self.assertEqual(len(response.robot_hand), 16)
        choose_discard.assert_called_once_with(robot_draw)
        self.assertIn("Suggested discard: 5p", output.getvalue())
        self.assertIn("No discard confirmed", output.getvalue())
        self.assertEqual(tuple(confirmed), self.tracker.event_history()[1:])
        self.assertEqual(len(confirmed), 6)
        self.assertEqual(self.tracker.snapshot().discards[0][0].tile_type, "1m")
        self.assertEqual(self.tracker.snapshot().win.seat, 0)

    def test_opening_event_validates_hand_and_seats(self):
        for event, message in (
            (replace(self.start, robot_seat=None), "robot seat"),
            (replace(self.start, seat=4), "Seat must be"),
            (replace(self.start, robot_hand=OPENING_HAND[:-1]), "16-tile"),
            (
                replace(self.start, robot_hand=(*OPENING_HAND[:-1], "1f")),
                "regular tile face",
            ),
        ):
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, message):
                GameStateTracker.replay([event])
