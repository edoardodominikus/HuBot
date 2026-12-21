"""Settle recovery (2026-12-17, run 20261217-202158: right pan stopped 5 counts short above W01, tolerance 4)."""
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_grasp_flow as tg          # noqa: E402

gt, ARM = tg.gt, tg.ARM
LEFT = {"approved": True, "rates_hz": [30, 50], "max_speed_raw_per_s": 100, "max_accel_raw_per_s2": 100,
        "max_points": 3000, "max_duration_s": 60}
DEST = [tg.TILE_W[0] - 40.0, tg.TILE_W[1] + 50.0]
MISS = "did not settle within tolerance: shoulder_pan -5"


class MissClient(tg.FakeClient):
    """Ends the named trajectory (or the plain moves after it) `off` counts short on shoulder_pan, `misses` times."""

    def __init__(self, log, label="move_above_the_tile", off=-5, misses=1, reason=MISS, **kw):
        super().__init__(log, **kw)
        self.label, self.off, self.misses, self.reason = label, off, misses, reason

    def call(self, cmd, **kw):
        r = super().call(cmd, **kw)
        hit = (cmd == "traj" and kw.get("label") == self.label) or (cmd == "move" and self.missing and kw.get("settle"))
        if r.get("ok") and hit and self.misses > 0:
            self.misses -= 1
            self.missing = self.misses > 0
            self.pos["shoulder_pan"] += self.off
            return {"ok": False, "stop": True, "reason": self.reason, "pos": dict(self.pos)}
        if cmd == "traj" and kw.get("label") == self.label and r.get("ok"):
            self.missing = False
        return r

    missing = False


def run(approved, tmp_path, **kw):
    f = tmp_path / "settle_recovery.json"
    f.write_text(json.dumps({"approved": approved}))
    holder = {}

    class C(MissClient):
        def __init__(self, log, **k):
            super().__init__(log, **dict(k, **kw))
            holder["c"] = self
    with mock.patch.object(gt, "SETTLE_RECOVERY_FILE", f), mock.patch.object(tg, "FakeClient", C):
        job, c, model = tg.run_job(False, place_mm=DEST, streaming=dict(LEFT), then_keys="r")
    return job, c


def statuses(job):
    return " ".join(e.get("status", "") for e in job.events)


def misses(job):
    return [e for e in job.events if "settle_miss" in e]


def test_not_approved_stops_exactly_as_before(tmp_path):
    job, c = run(False, tmp_path)
    assert "STOPPED: move above the tile: did not settle" in statuses(job)
    assert misses(job)[0]["action"].startswith("stop: settle recovery not approved")
    assert not [k for cmd, k in c.calls if cmd == "move" and k.get("settle") and k["goal"] == c.pos]


def test_hover_a_few_counts_off_continues_to_the_wrist_alignment(tmp_path):
    job, c = run(True, tmp_path)
    assert "tile moved" in statuses(job), statuses(job)
    m = misses(job)
    assert len(m) == 1 and m[0]["action"].startswith("accepted") and m[0]["off_raw"]["shoulder_pan"] == -5


def test_more_than_the_accept_band_at_the_hover_settles_again(tmp_path):
    job, c = run(True, tmp_path, off=-14, misses=1)
    assert "tile moved" in statuses(job), statuses(job)
    assert [e["action"] for e in misses(job)] == ["settle again"]
    assert any(e.get("settle_recovered") == "move above the tile" for e in job.events)


def test_a_joint_far_off_still_stops(tmp_path):
    """Run 20261216-224314: elbow +92 is not a settle problem, it may be blocked."""
    job, c = run(True, tmp_path, off=-40)
    assert "STOPPED: move above the tile" in statuses(job)
    assert misses(job)[0]["action"].startswith("stop: more than 20")


def test_retries_are_bounded_then_it_stops(tmp_path):
    job, c = run(True, tmp_path, off=-14, misses=10)
    assert "STOPPED: move above the tile" in statuses(job)
    acts = [e["action"] for e in misses(job)]
    assert acts == ["settle again", "settle again", "stop: retries used"], acts


def test_a_miss_away_from_the_hover_settles_again_but_is_never_just_accepted(tmp_path):
    job, c = run(True, tmp_path, label="lift_the_tile", off=-5, misses=1)
    assert "tile moved" in statuses(job), statuses(job)
    m = misses(job)
    assert [e["action"] for e in m] == ["settle again"] and not m[0]["near_ok"]


def job_of(cls, client, tmp_path, **cfg):
    """A run of class `cls` (by name) with nothing but what the recovery needs."""
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(dict(dict(approved=True), **cfg)))
    job = type(cls, (gt.Grasp,), {}).__new__(type(cls, (gt.Grasp,), {}))
    job.arm, job.stop_requested, job.events, job.client = "right", False, [], client
    job.log, job.say, job.check_temps = job.events.append, (lambda s: None), (lambda: None)
    job.model = tg.RealArmModel()
    return job, mock.patch.object(gt, "SETTLE_RECOVERY_FILE", f)


AT = {j: 2000 for j in ARM}
OFF = {"ok": False, "stop": True, "reason": MISS, "pos": dict(AT, shoulder_pan=1995)}
FLOWS = json.loads((ROOT / "configs/settle_recovery.json").read_text())["flows"]


class Replies:
    """A motor client that answers from a list."""
    def __init__(self, *replies):
        self.replies, self.sent, self.others = list(replies), [], []

    def call(self, cmd, **kw):
        self.sent.append((cmd, kw, getattr(self, "defer_settle", False)))
        return self.replies.pop(0)

    def stop_others(self, reason):
        self.others.append(reason)


GOOD = {"ok": True, "pos": dict(AT)}


def test_only_the_named_flows_recover(tmp_path):
    for cls, ok in (("WebFlip", True), ("TurnPush", True), ("CalibSweep", False), ("AirSweep", False), ("Stand", False)):
        c = Replies(OFF, GOOD)
        job, cfg = job_of(cls, c, tmp_path, flows=FLOWS)
        with cfg:
            if ok:
                assert job._move_once(AT, "go")["ok"] and len(c.sent) == 2 and not c.others
            else:
                try:
                    job._move_once(AT, "go")
                    raise AssertionError("not stopped")
                except gt.Halt:
                    assert len(c.sent) == 1


def test_contact_checked_and_excluded_moves_are_sent_once(tmp_path):
    for kw in (dict(contact={"joints": [], "delta": 20}), dict(recover=False)):
        c = Replies(OFF)
        job, cfg = job_of("WebFlip", c, tmp_path, flows=FLOWS)
        with cfg:
            try:
                job._move_once(AT, "near a tile", **kw)
                raise AssertionError("not stopped")
            except gt.Halt:
                assert len(c.sent) == 1 and "recover" not in c.sent[0][1]


def test_jaws_stopped_by_the_miss_finish_their_motion(tmp_path):
    c = Replies(OFF, GOOD, {"ok": True, "pos": 2500, "goal": 2500})
    job, cfg = job_of("WebFlip", c, tmp_path, flows=FLOWS)
    with cfg:
        r = job._move_once(AT, "above", gripper=2500)
    assert [s[0] for s in c.sent] == ["move", "move", "gripper"] and r["gripper"]["pos"] == 2500
    assert "gripper" not in c.sent[1][1]


def test_a_failed_recovery_passes_the_held_back_stop_on(tmp_path):
    c = Replies(OFF, OFF, OFF)
    job, cfg = job_of("WebHuPush", c, tmp_path, flows=FLOWS)
    with cfg:
        try:
            job._move_once(AT, "go")
            raise AssertionError("not stopped")
        except gt.Halt:
            assert c.others == [MISS] and c.defer_settle is False
    c = Replies(OFF)                                  # and when the recovery itself ends in a temperature limit

    def hot():
        raise gt.AutoReturn("hot")
    job, cfg = job_of("WebHuPush", c, tmp_path, flows=FLOWS)
    job.check_temps = hot
    with cfg:
        try:
            job._move_once(AT, "go")
            raise AssertionError("not raised")
        except gt.AutoReturn:
            assert len(c.others) == 1 and c.defer_settle is False


def test_both_arms_at_once_needs_its_own_approval(tmp_path):
    for two, cls, active, sent in ((False, "GatedWebHuPush", False, 1), (True, "GatedWebHuPush", True, 2),
                                   (False, "WebParkArm", True, 1), (False, "WebParkArm", False, 2)):
        c = Replies(OFF, GOOD)
        c.other_arm_active = lambda: active
        job, cfg = job_of(cls, c, tmp_path, flows=FLOWS, two_arm_approved=two)
        with cfg:
            try:
                job._move_once(AT, "go")
            except gt.Halt:
                assert sent == 1
        assert len(c.sent) == sent and all(s[2] is (sent == 2) for s in c.sent), (cls, two)


def test_flip_moves_with_the_tile_on_the_table_are_excluded():
    import re
    src = (ROOT / "scripts/flip_tile.py").read_text()
    for what in ("lower onto its end", "flip arc", "lower back down the arc", "lay it down face down"):
        assert re.search(rf'self\.flow\(\w+, "{what}", recover=False\)', src), what


def test_an_alignment_move_retries_first_and_is_accepted_only_at_the_end(tmp_path):
    import types
    f = tmp_path / "ok.json"
    f.write_text('{"approved": true}')
    target = {j: 2000 for j in ARM}
    miss = {"ok": False, "stop": True, "reason": MISS, "pos": dict(target, shoulder_pan=1995)}
    for near, ok in (("last", True), (False, False)):
        job = gt.Grasp.__new__(gt.Grasp)
        sent = []
        job.arm, job.stop_requested, job.log = "right", False, lambda e: None
        job.say, job.check_temps = (lambda s: None), (lambda: None)
        job.client = types.SimpleNamespace(call=lambda cmd, **kw: (sent.append((cmd, kw)), miss)[1])
        with mock.patch.object(gt, "SETTLE_RECOVERY_FILE", f):
            r = job.recover_settle(miss, target, "alignment move", near)
        assert r["ok"] is ok
        assert sent == [("move", {"goal": target, "settle": True})] * 2


def test_other_stops_are_never_recovered(tmp_path):
    job, c = run(True, tmp_path, reason="tracking limit: elbow_flex lag 120")
    assert "STOPPED: move above the tile: tracking limit" in statuses(job)
    assert not misses(job)
