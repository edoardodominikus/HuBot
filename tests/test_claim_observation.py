from unittest import TestCase

from demos.game_state import OPENING_HAND, confirm
from xlerobot_mahjong.claim_observation import ClaimObserver, TableZone
from xlerobot_mahjong.game_state import EventType, GameEvent, GameStateTracker, Phase
from xlerobot_mahjong.yolo import Detection


class ClaimObservationTests(TestCase):
    def setUp(self):
        zones = [
            TableZone(seat, kind, (seat * 100, y, (seat + 1) * 100, y + 50))
            for seat in range(4)
            for kind, y in (("discard", 0), ("meld", 50))
        ]
        self.observer = ClaimObserver(zones, stable_frames=2)
        self.tracker = GameStateTracker.replay(
            [
                GameEvent(
                    "start",
                    1,
                    EventType.HAND_STARTED,
                    1,
                    robot_seat=0,
                    robot_hand=OPENING_HAND,
                )
            ]
        )
        confirm(self.tracker, EventType.DRAW_CONFIRMED, 1)
        self.discard = confirm(self.tracker, EventType.DISCARD_CONFIRMED, 1, "3m")
        self.before = [Detection("3m", 0.99, [115, 15, 125, 25])]

    @staticmethod
    def exposed(seat):
        left = seat * 100
        return [
            Detection(face, 0.99, [left + x, 65, left + x + 8, 73])
            for x, face in enumerate(("2m", "3m", "4m"), start=10)
        ]

    def observe(self, detections):
        return self.observer.observe(self.tracker.snapshot(), detections)

    def test_stable_chi_requires_discard_to_leave_and_hands_play_over_once(self):
        for frame in (
            self.before,
            self.before,
            self.before + self.exposed(2),
            self.exposed(2),
            [],
            self.exposed(2),
        ):
            self.assertIsNone(self.observe(frame))
        claim = self.observe(self.exposed(2))
        self.assertEqual(claim.event_type, EventType.CHI_CONFIRMED)
        self.assertEqual(claim.seat, 2)
        self.assertEqual(claim.source_event_id, self.discard.event_id)
        self.assertEqual(self.tracker.snapshot().phase, Phase.AWAITING_RESPONSE)
        self.assertTrue(self.tracker.apply_event(claim))
        self.assertIsNone(self.observe(self.exposed(2)))
        self.assertFalse(self.tracker.apply_event(claim))
        state = self.tracker.snapshot()
        self.assertEqual((state.current_seat, state.phase), (2, Phase.AWAITING_DISCARD))

    def test_wrong_seat_ambiguous_groups_and_missing_baseline_yield_no_claim(self):
        for frame in (
            self.exposed(2),
            self.exposed(2),
            self.before,
            self.before,
            self.exposed(3),
            self.exposed(3),
            self.exposed(2) + self.exposed(3),
            self.exposed(2) + self.exposed(3),
        ):
            self.assertIsNone(self.observe(frame))
