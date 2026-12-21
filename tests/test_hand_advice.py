"""Tiles HuBot needs to win (scripts/hand_advice.py), checked against the project's solver."""

import random
from collections import Counter

from scripts import hand_advice as ha
from xlerobot_mahjong.practice_strategy import FACES, _counts, _shanten


def faces(rows):
    return {r["tile"] for r in rows}


def test_waiting_hand_names_the_winning_tiles():
    a = ha.advise("1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z".split())
    assert a["state"] == "waiting" and faces(a["needs"]) == {"5s", "8s"} and a["sets"] == 4 and a["pair"]
    assert [b for b in a["blocks"] if b["kind"] == "almost"][0]["needs"] == ["5s", "8s"]


def test_single_wait_for_the_pair_counts_own_copies():
    a = ha.advise("1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 5z 5z 5z 6z".split())
    assert a["state"] == "waiting" and a["needs"] == [dict(tile="6z", left=3)] and not a["pair"]


def test_winning_and_drawn_hands():
    win = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 8s 5z 5z".split()
    assert ha.advise(win)["state"] == "win"
    a = ha.advise(win[:-3] + ["5z", "5z", "1z"])
    assert a["discard"] == "1z" and a["state"] == "waiting" and faces(a["needs"]) == {"5s", "8s"}


def test_unread_or_impossible_hands_are_not_guessed():
    assert ha.advise(["1m"] * 5 + ["2m"] * 11)["state"] == "unsure"
    assert ha.advise("1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z".split())["state"] == "unsure"
    assert ha.advise([])["state"] == "empty"
    assert "declared" in ha.advise("1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 5z 5z".split())["note"]


def test_blocks_agree_with_the_solver_on_random_hands():
    rng, wall = random.Random(1), [f for f in FACES for _ in range(4)]
    for _ in range(60):
        hand = rng.sample(wall, rng.choice((16, 16, 13)))
        c = _counts(tuple(hand))
        exposed = (17 - len(hand)) // 3
        got = ha._blocks(c, exposed)
        assert got[0] == _shanten(c, exposed)
        assert Counter(FACES[i] for _, idx in got[3] for i in idx) == Counter(hand)


class Live:
    def __init__(self, racks):
        self.racks, self.n = racks, 0

    def read(self):
        self.n += 1
        return dict(stamp=self.n, rack=self.racks[min(self.n, len(self.racks)) - 1])


def test_one_wrong_frame_does_not_change_the_hand():
    good = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z".split() + [None]
    bad = ["9m", *good[1:]]
    w = ha.HandWatch(Live([good, good, bad, good]))
    assert w.view()["state"] == w.view()["state"] == "reading"
    assert w.view()["state"] == "reading" or w.view()["rack"] == good
    assert w.view()["rack"] == good
