from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

from demos.game_state import OPENING_HAND, run_console
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker, Phase
from xlerobot_mahjong.practice_strategy import can_hu, choose_response, rank_discards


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

    def test_robot_chi_moves_tiles_to_meld_and_can_win_later(self):
        hand = tuple("1p 2p 3p 4p 5p 6p 1s 2s 3s 7s 8s 9s 5z 7z 2m 4m".split())
        self.tracker = GameStateTracker.replay(
            [replace(self.start, seat=3, robot_hand=hand)]
        )
        self.apply(EventType.DRAW_CONFIRMED, 3)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 3, "3m")
        claim = GameEvent(
            "chi",
            4,
            EventType.CHI_CONFIRMED,
            0,
            source_event_id=discard.event_id,
            meld_tiles=("2m", "3m", "4m"),
        )
        self.assert_rejected(replace(claim, seat=2), "next seat")
        self.assert_rejected(replace(claim, seat=3), "own discard")
        self.assert_rejected(replace(claim, source_event_id="stale"), "reference")
        self.assert_rejected(
            replace(claim, meld_tiles=("2m", "3m", "5m")), "declared claim"
        )
        self.assert_rejected(replace(claim, meld_tiles=("1m", "2m", "3m")), "absent")
        self.assertTrue(self.tracker.apply_event(claim))
        self.assertFalse(self.tracker.apply_event(claim))
        state = self.tracker.snapshot()
        self.assertEqual((state.current_seat, state.phase), (0, Phase.AWAITING_DISCARD))
        self.assertEqual(state.robot_hand, hand[:-2])
        self.assertEqual(state.melds[0], (claim,))
        self.assertEqual(state.discards[3], ())
        self.assertEqual(state.visible_tile_counts()["3m"], 1)
        self.assertFalse(can_hu(state))
        self.assertEqual(rank_discards(state, ["7z"])[0]["shanten"], 0)
        self.assert_rejected(
            GameEvent("draw", 5, EventType.DRAW_CONFIRMED, 0, "1z"), "DISCARD"
        )
        discarded = self.apply(EventType.DISCARD_CONFIRMED, 0, "7z")
        self.apply(EventType.NO_CLAIM_CONFIRMED, 0, source=discarded.event_id)
        self.apply(EventType.DRAW_CONFIRMED, 1)
        self.apply(EventType.DISCARD_CONFIRMED, 1, "5z")
        self.assertTrue(can_hu(self.tracker.snapshot()))

    def test_pong_and_kong_redirect_turn_to_claimant_and_replay(self):
        self.apply(EventType.DRAW_CONFIRMED, 1)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 1, "7z")
        pong = GameEvent(
            "pong",
            4,
            EventType.PONG_CONFIRMED,
            3,
            source_event_id=discard.event_id,
            meld_tiles=("7z",) * 3,
        )
        self.assertTrue(self.tracker.apply_event(pong))
        self.assertEqual(self.tracker.snapshot().current_seat, 3)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 3, "2p")
        kong = GameEvent(
            "kong",
            6,
            EventType.KONG_CONFIRMED,
            1,
            source_event_id=discard.event_id,
            meld_tiles=("2p",) * 4,
        )
        self.assert_rejected(replace(kong, meld_tiles=("2p",) * 3), "declared claim")
        self.assert_rejected(replace(kong, seat=0), "absent")
        self.assertTrue(self.tracker.apply_event(kong))
        state = self.tracker.snapshot()
        self.assertEqual(
            (state.current_seat, state.phase), (1, Phase.AWAITING_REPLACEMENT_DRAW)
        )
        self.assert_rejected(
            GameEvent("draw", 7, EventType.DRAW_CONFIRMED, 1), "REPLACEMENT"
        )
        self.assert_rejected(
            GameEvent("discard", 7, EventType.DISCARD_CONFIRMED, 1, "3p"), "REPLACEMENT"
        )
        self.assert_rejected(
            GameEvent("draw", 7, EventType.REPLACEMENT_DRAW_CONFIRMED, 2), "seat 1"
        )
        self.apply(EventType.REPLACEMENT_DRAW_CONFIRMED, 1)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 1, "3p")
        self.apply(EventType.NO_CLAIM_CONFIRMED, 1, source=discard.event_id)
        state = self.tracker.snapshot()
        self.assertEqual((state.current_seat, state.phase), (2, Phase.AWAITING_DRAW))
        self.assertEqual(
            state, GameStateTracker.replay(self.tracker.event_history()).snapshot()
        )

    def test_opponent_claim_cannot_expose_impossible_fifth_copy(self):
        self.apply(EventType.DRAW_CONFIRMED, 1)
        discard = self.apply(EventType.DISCARD_CONFIRMED, 1, "1m")
        self.assert_rejected(
            GameEvent(
                "kong",
                4,
                EventType.KONG_CONFIRMED,
                2,
                source_event_id=discard.event_id,
                meld_tiles=("1m",) * 4,
            ),
            "four known copies",
        )

    def response_fixture(self, extra_tiles, seat, face):
        base = "1p 2p 3p 4p 5p 6p 1s 2s 3s 7s 8s 9s"
        hand = tuple(f"{base} {extra_tiles}".split())
        self.tracker = GameStateTracker.replay(
            [replace(self.start, seat=seat, robot_hand=hand)]
        )
        self.apply(EventType.DRAW_CONFIRMED, seat)
        return self.apply(EventType.DISCARD_CONFIRMED, seat, face)

    def test_robot_prefers_a_useful_chi_or_pong(self):
        for extra, seat, face, action, meld in (
            ("5z 7z 2m 4m", 3, "3m", "chi", ("2m", "3m", "4m")),
            ("1z 1z 5z 7z", 2, "1z", "pong", ("1z",) * 3),
        ):
            with self.subTest(action=action):
                discard = self.response_fixture(extra, seat, face)
                before = self.tracker.snapshot()
                choice = choose_response(before)
                self.assertEqual(choice.action, action)
                self.assertEqual(choice.source_event_id, discard.event_id)
                self.assertEqual(choice.meld_tiles, meld)
                self.assertEqual(self.tracker.snapshot(), before)
                claim_type = EventType[f"{action.upper()}_CONFIRMED"]
                self.assertTrue(
                    self.tracker.apply_event(
                        GameEvent(
                            "confirmed-claim",
                            4,
                            claim_type,
                            0,
                            source_event_id=choice.source_event_id,
                            meld_tiles=choice.meld_tiles,
                        )
                    )
                )
                after = self.tracker.snapshot()
                self.assertEqual(
                    (after.current_seat, after.phase), (0, Phase.AWAITING_DISCARD)
                )
                self.assertIn(choice.next_discard, after.robot_hand)

    def test_robot_passes_on_a_tied_chi_and_cannot_chi_out_of_turn(self):
        self.response_fixture("5z 2m 3m 4m", 3, "1m")
        self.assertEqual(choose_response(self.tracker.snapshot()).action, "pass")
        self.response_fixture("5z 7z 2m 4m", 2, "3m")
        self.assertEqual(choose_response(self.tracker.snapshot()).action, "pass")
        self.response_fixture("5z 7z 2m 4m", 3, "3m")
        self.assertEqual(
            choose_response(self.tracker.snapshot(), allowed_melds=set()).action,
            "pass",
        )

    def test_robot_prefers_hu_and_considers_a_kong_replacement_draw(self):
        self.response_fixture("5z 5z 2m 4m", 3, "3m")
        self.assertEqual(choose_response(self.tracker.snapshot()).action, "hu")
        self.response_fixture("1z 1z 1z 5z", 2, "1z")
        before = self.tracker.snapshot()
        choice = choose_response(before)
        self.assertEqual(choice.action, "kong")
        self.assertEqual(choice.meld_tiles, ("1z",) * 4)
        self.assertIsNone(choice.next_discard)
        self.assertEqual(
            choose_response(before, replacement_available=False).action, "pass"
        )
        self.tracker.apply_event(
            GameEvent(
                "confirmed-kong",
                4,
                EventType.KONG_CONFIRMED,
                0,
                source_event_id=choice.source_event_id,
                meld_tiles=choice.meld_tiles,
            )
        )
        self.assertEqual(self.tracker.snapshot().phase, Phase.AWAITING_REPLACEMENT_DRAW)
        self.apply(EventType.REPLACEMENT_DRAW_CONFIRMED, 0, "5z")
        self.assertTrue(can_hu(self.tracker.snapshot()))

    def test_console_proposes_robot_claim_without_confirming_it(self):
        self.response_fixture("5z 7z 2m 4m", 3, "3m")
        history = self.tracker.event_history()
        with (
            patch("builtins.input", return_value="quit"),
            redirect_stdout(StringIO()) as output,
        ):
            run_console(
                self.tracker, check_hu=can_hu, respond_to_discard=choose_response
            )
        self.assertIn("Robot proposes CHI with 2m 3m 4m.", output.getvalue())
        self.assertEqual(self.tracker.event_history(), history)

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
