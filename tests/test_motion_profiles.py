"""Motion profile editor, phases 1 and 2 (scripts/motion_profiles.py, scripts/motion_benchmark.py): drafts, validation and
log reading only. No serial port, no motor, and nothing is written into so101_workspace."""

import hashlib
import json
import threading
from types import SimpleNamespace

import pytest

from scripts import motion_benchmark as mb
from scripts import motion_profiles as mp


def ws_hashes():
    return {a: hashlib.sha256((mp.WS / mp.FILES[a]).read_bytes()).hexdigest() for a in mp.ARMS}


@pytest.fixture
def store(tmp_path):
    before = ws_hashes()
    s = mp.Store(tmp_path / "profiles")
    yield s
    assert ws_hashes() == before            # nothing here may write the arms' motion.json


def test_both_live_files_pass_the_motor_servers_own_checks():
    for arm in mp.ARMS:
        out = mp.validate(arm, mp.values_of(mp.read_live(arm)[0]))
        assert not [o for o in out if o["level"] in ("error", "outside")], out
        assert out[-1]["level"] == "ok"


def test_rows_show_counts_and_degrees_and_name_what_the_controller_does_not_have():
    rows = {r["key"]: r for r in mp.rows(mp.read_live("left")[0])}
    assert rows["travel_speed"]["degrees"] == pytest.approx(rows["travel_speed"]["value"] * 360 / 4096, abs=0.01)
    assert rows["travel_peak"]["value"] == rows["travel_speed"]["value"] * 1.5
    assert rows["deceleration"]["kind"] == "shared" and rows["push_speed"]["kind"] == "shared"
    assert rows["interp_hz"]["value"] == 10 and rows["interp_hz"]["kind"] == "fixed"
    assert not any("approved" in str(mp.BY_KEY[k].get("path")) for k in mp.EDITABLE)


def test_values_above_the_envelope_are_outside_and_the_servers_refusals_are_errors(ws):
    out = mp.validate("left", dict(travel_speed=120))
    assert any(o["level"] == "outside" and o["key"] == "travel_speed" for o in out)
    assert any(o["level"] == "error" and "would refuse" in o["text"] for o in out)     # 180 peak > motor cap 150
    assert any(o["level"] == "error" for o in mp.validate("right", dict(acceleration=0)))     # 0 = no limit
    assert any(o["level"] == "error" for o in mp.validate("left", dict(approved=True)))
    slower = mp.validate("left", dict(travel_speed=60, descend_speed=15))
    assert slower[-1]["level"] == "ok"


def test_the_baseline_is_written_once_and_never_again(tmp_path, store):
    first = json.loads(store.file.read_text())["baseline"]
    snap = (store.dir / "baseline" / "left_motion.json").read_bytes()
    pid = store.create("draft")
    store.save_draft(pid, dict(travel_speed=50), "left")
    again = mp.Store(store.dir)
    assert again.data["baseline"] == first and (store.dir / "baseline" / "left_motion.json").read_bytes() == snap
    with pytest.raises(ValueError):
        store.rename("baseline", "x")


def test_a_both_arms_edit_keeps_each_arms_own_values(store):
    pid = store.create("both")
    store.save_draft(pid, dict(travel_speed=80), "both")
    p = store.get(pid)
    live = {a: mp.values_of(mp.read_live(a)[0]) for a in mp.ARMS}
    for a in mp.ARMS:
        assert p["values"][a]["travel_speed"] == 80
        assert {k: v for k, v in p["values"][a].items() if k != "travel_speed"} == \
            {k: v for k, v in live[a].items() if k != "travel_speed"}
    assert p["values"]["left"]["max_move"] != p["values"]["right"]["max_move"]        # 800 and 400 stay
    with pytest.raises(ValueError, match="Not a setting"):
        store.save_draft(pid, {"approved": True}, "both")
    assert p["versions"][-1][1] == "draft" and p["compatibility"]["left"]["calibration_sha"]


def test_versions_compare_restore_and_rollback(store):
    pid = store.create("v")
    store.save_draft(pid, dict(descend_speed=15), "right")
    d = mp.compare(store, ["live", None], [pid, 2])
    assert d["right"] == {"descend_speed": [20, 15]} and d["left"] == {}
    assert store.get(pid, 2)["differences"]["right"] == {"descend_speed": [20, 15]}
    v = store.restore_original(pid)
    assert store.get(pid, v)["values"] == store.get("baseline")["values"]
    with pytest.raises(ValueError, match="no earlier physically tested"):
        store.rollback(pid)
    store.data["profiles"][pid]["versions"][0]["status"] = "physically_tested"   # as a later phase would record it
    v = store.rollback(pid)
    assert store.get(pid, v)["values"] == store.get(pid, 1)["values"] and store.get(pid, v)["status"] == "draft"


def test_export_and_import_treat_the_file_as_data(store):
    pid = store.create("e")
    doc = store.export(pid)
    nid = store.import_(json.loads(json.dumps(doc)))
    assert store.get(nid)["values"] == store.get(pid)["values"] and store.get(nid)["status"] == "draft"
    for bad in (dict(doc, extra=1), dict(doc, values={"left": {"approved": True}}), dict(doc, values={"middle": {}}),
                dict(doc, format="other")):
        with pytest.raises(ValueError):
            store.import_(bad)


def test_marking_test_results_is_not_built_and_the_original_is_never_approved_directly(store):
    with pytest.raises(ValueError, match="not recorded"):
        mp.command(store, dict(action="mark", id="baseline"))
    with pytest.raises(ValueError, match="New from original"):
        mp.command(store, dict(action="approve", id="baseline", v=0, arm="left", words="yes approve"))


# phase 2: approval and activation, always on a copy of the workspace -----------------------------------------------
def _mirror(src, dst, keep):
    """dst: links to everything in src except the relative paths in keep, which are copied (and may be written)."""
    dst.mkdir()
    for x in src.iterdir():
        rel = x.name
        inner = [k.split("/", 1)[1] for k in keep if k.startswith(rel + "/")]
        if inner:
            _mirror(x, dst / rel, inner)
        elif rel in keep:
            (dst / rel).write_bytes(x.read_bytes())
        else:
            (dst / rel).symlink_to(x)


@pytest.fixture
def ws(tmp_path, monkeypatch):
    real = ws_hashes()
    fake = tmp_path / "ws"
    _mirror(mp.WS, fake, ["configs/motion.json", "configs/right/motion.json", "configs/calibration/so101_left.json"])
    # the tests start from the left arm values of 2026-12-16 (the operator saved faster ones on 12-17 00:36)
    left = fake / "configs/motion.json"
    d = json.loads(left.read_text())
    d["acceleration_raw"], d["multi_joint"]["servo_speed_raw"] = 1, 150
    d["streaming"]["max_speed_raw_per_s"], d["streaming"]["max_accel_raw_per_s2"] = 100, 100
    d["reviewed_by"] = d["reviewed_by"].split(" | 2026-12-17 00:36")[0]
    left.write_text(json.dumps(d, indent=2) + "\n")
    mp._server_checks()                      # import the server's validators from the real workspace once
    monkeypatch.setattr(mp, "WS", fake)
    yield fake
    monkeypatch.undo()
    assert ws_hashes() == real               # the real motion.json files were never written


@pytest.fixture
def wstore(ws, tmp_path):
    return mp.Store(tmp_path / "profiles")


def _slower(store, arm="left", **change):
    pid = store.create("slower")
    v = store.save_draft(pid, change or dict(travel_speed=60), arm)
    return pid, v


still = lambda: None


def test_approval_needs_typed_words_and_changes_nothing_on_the_arm(ws, wstore):
    before = (ws / mp.FILES["left"]).read_bytes()
    pid, v = _slower(wstore)
    for bad in ("", "  ", "ok", "yes | approve", "x" * 400):
        with pytest.raises(ValueError, match="Type your approval"):
            wstore.approve(pid, v, "left", bad)
    with pytest.raises(ValueError, match="one arm at a time"):
        wstore.approve(pid, v, "both", "yes approve travel 60")
    wstore.approve(pid, v, "left", "yes approve travel 60")
    ver = wstore.get(pid, v)
    assert ver["status"] == "approved" and ver["approvals"]["left"]["words"] == "yes approve travel 60"
    assert "right" not in ver["approvals"]
    assert (ws / mp.FILES["left"]).read_bytes() == before
    assert mp.Store(wstore.dir).get(pid, v)["approvals"]["left"]       # kept on disk


def test_activation_is_refused_unless_approved_still_and_inside_the_envelope(ws, wstore):
    before = (ws / mp.FILES["left"]).read_bytes()
    pid, v = _slower(wstore)
    with pytest.raises(ValueError, match="not approved"):
        wstore.activate(pid, v, "left", still)
    wstore.approve(pid, v, "left", "yes approve travel 60")
    with pytest.raises(ValueError, match="Not now: an arm process is running"):
        wstore.activate(pid, v, "left", lambda: "an arm process is running: arm_server")
    with pytest.raises(ValueError, match="check is missing"):
        wstore.activate(pid, v, "left")
    with pytest.raises(ValueError, match="not approved for the right"):
        wstore.activate(pid, v, "right", still)
    too = wstore.save_draft(pid, dict(servo_speed=400), "left")                            # above what the server accepts
    with pytest.raises(ValueError, match="at most 360"):
        wstore.approve(pid, too, "left", "yes approve 400")
    assert (ws / mp.FILES["left"]).read_bytes() == before
    assert not [x for x in (ws / "configs").glob("motion.json.bak-*-profile") if not x.is_symlink()]


def test_activation_backs_up_writes_only_the_profile_and_records_the_words(ws, wstore):
    right_before = (ws / mp.FILES["right"]).read_bytes()
    path = ws / mp.FILES["left"]
    before = path.read_bytes()
    old = json.loads(before)
    pid, v = _slower(wstore, travel_speed=60, descend_speed=15)
    wstore.approve(pid, v, "left", "yes approve travel 60 descend 15")
    rec = wstore.activate(pid, v, "left", still)
    backup = ws / "configs" / rec["backup"].split("/")[-1]
    assert backup.read_bytes() == before
    new = json.loads(path.read_text())
    assert path.read_text().endswith("}\n") and path.read_text().startswith('{\n  "approved"')
    assert list(new) == list(old)                                         # key order kept
    assert new["multi_joint"]["max_speed_raw_per_s"] == 60 and new["grasp"]["descend_speed_raw_per_s"] == 15
    assert rec["changes"] == {"travel_speed": [old["multi_joint"]["max_speed_raw_per_s"], 60],
                              "descend_speed": [old["grasp"]["descend_speed_raw_per_s"], 15]}
    assert new["reviewed_by"].startswith(old["reviewed_by"] + " | ")
    tail = new["reviewed_by"][len(old["reviewed_by"]):]
    assert "'yes approve travel 60 descend 15'" in tail and "multi_joint.max_speed_raw_per_s" in tail
    for k in old:
        if k not in ("multi_joint", "grasp", "reviewed_by"):
            assert new[k] == old[k]
    assert {k: x for k, x in new["multi_joint"].items() if k != "max_speed_raw_per_s"} == \
        {k: x for k, x in old["multi_joint"].items() if k != "max_speed_raw_per_s"}
    assert mp.validate("left", mp.values_of(new), wstore.envelope("left"))[-1]["level"] == "ok"
    assert wstore.active()["left"]["matches"] and wstore.data["history"][-1]["what"] == "activate"
    assert (ws / mp.FILES["right"]).read_bytes() == right_before                      # the right arm untouched
    with pytest.raises(ValueError, match="already runs"):
        wstore.activate(pid, v, "left", still)
    # going back up to the original values is inside the envelope
    back = wstore.restore_original(pid)
    wstore.approve(pid, back, "left", "yes go back to the original")
    wstore.activate(pid, back, "left", still)
    assert mp.values_of(json.loads(path.read_text())) == mp.values_of(old)


def test_a_file_the_motor_server_would_refuse_is_put_back_byte_for_byte(ws, wstore, monkeypatch):
    path = ws / mp.FILES["left"]
    before = path.read_bytes()
    pid, v = _slower(wstore)
    wstore.approve(pid, v, "left", "yes approve travel 60")
    real = mp._server_checks

    def refusing():
        _, s, g = real()

        def no(profile, calibration):           # refuses only the file activation wrote
            if "Activated profile" in str(profile.get("reviewed_by")):
                raise ValueError("refused for the test")
        return no, s, g
    monkeypatch.setattr(mp, "_server_checks", refusing)
    with pytest.raises(ValueError, match="Activation undone"):
        wstore.activate(pid, v, "left", still)
    assert path.read_bytes() == before
    assert not any(h["what"] == "activate" for h in wstore.data.get("history", []))


def test_a_limit_the_operator_raised_in_the_file_later_is_inside_the_envelope(ws, wstore):
    path = ws / mp.FILES["right"]
    prof = json.loads(path.read_text())
    base = wstore.envelope("right")["stream_speed"]
    prof["streaming"]["max_speed_raw_per_s"] = base + 10          # as an approved change made outside the editor
    path.write_text(json.dumps(prof, indent=2) + "\n")
    assert wstore.envelope("right")["stream_speed"] == base + 10
    assert wstore.data["baseline"]["arms"]["right"]["values"]["stream_speed"] == base        # the original is kept
    pid = wstore.create("from the file")
    assert not [o for o in wstore.get(pid)["validation"]["right"] if o["level"] in ("error", "outside")]
    v = wstore.save_draft(pid, dict(stream_speed=base + 20), "right")
    assert any(o["level"] == "outside" for o in wstore.get(pid, v)["validation"]["right"])


def test_a_changed_motor_calibration_blocks_approval_and_activation(ws, wstore):
    pid, v = _slower(wstore)
    wstore.approve(pid, v, "left", "yes approve travel 60")
    cal = ws / "configs/calibration/so101_left.json"
    cal.write_bytes(cal.read_bytes() + b" ")
    with pytest.raises(ValueError, match="calibration changed"):
        wstore.activate(pid, v, "left", still)


def test_the_page_command_checks_the_dashboard_run_and_the_arm_processes(ws, wstore, monkeypatch):
    pid, v = _slower(wstore)
    mp.command(wstore, dict(action="approve", id=pid, v=v, arm="left", words="yes approve travel 60"))
    job = SimpleNamespace(finished=False, torque_on=True)
    wm = SimpleNamespace(lock=threading.Lock(), job=job, reading=False)
    with pytest.raises(ValueError, match="dashboard run is active"):
        mp.command(wstore, dict(action="activate", id=pid, v=v, arm="left"), wm)
    job.finished, job.torque_on = True, False
    from scripts import web_motion
    monkeypatch.setattr(web_motion, "other_arm_processes", lambda: ["1234 python arm_server.py"])
    with pytest.raises(ValueError, match="arm process is running"):
        mp.command(wstore, dict(action="activate", id=pid, v=v, arm="left"), wm)
    monkeypatch.setattr(web_motion, "other_arm_processes", lambda: [])
    r = mp.command(wstore, dict(action="activate", id=pid, v=v, arm="left"), wm)
    assert r["activated"]["changes"]["travel_speed"][1] == 60


def test_the_websites_own_idle_readers_do_not_block_a_save(monkeypatch):
    from scripts import web_motion
    from scripts.twin_feedback import DualFeedback
    reader = lambda pid, code=None: SimpleNamespace(idle=SimpleNamespace(pid=pid, poll=lambda: code))
    feeds = dict(left=reader(11), right=reader(22))
    wm = SimpleNamespace(lock=threading.Lock(), job=None, reading=False,
                         twin_feedback=SimpleNamespace(arms=feeds, busy=lambda p: DualFeedback.busy(SimpleNamespace(arms=feeds), p)),
                         holds=dict(left=SimpleNamespace(active=False), right=SimpleNamespace(active=False)))
    lines = ["11 python scripts/joint_stream.py --arm left", "22 python scripts/joint_stream.py --arm right"]
    monkeypatch.setattr(web_motion, "other_arm_processes", lambda: list(lines))
    assert mp.arm_busy(wm) is None
    lines.append("33 python scripts/joint_stream.py --arm left")           # someone else's reader
    assert "33 python" in mp.arm_busy(wm) and "11 python" not in mp.arm_busy(wm)
    lines[-1] = "44 python arm_server.py --arm left"                       # a motor server
    assert "44 python" in mp.arm_busy(wm)
    lines.pop()
    wm.holds["left"].active = True
    assert "hold the left arm" in mp.arm_busy(wm)
    wm.holds["left"].active, wm.job = False, SimpleNamespace(finished=False, torque_on=True)
    assert mp.arm_busy(wm) == "a dashboard run is active"


def test_telemetry_reads_the_job_without_touching_the_heartbeat():
    job = SimpleNamespace(finished=False, arm="left", mode="hu", torque_on=True, client=SimpleNamespace(hello={}),
                          events=[{"status": "Pushing H05 (2/11)"},
                                  {"call": {"cmd": "move", "goal": {"elbow_flex": 100}, "speed": 20, "contact": {}},
                                   "reply": {"pos": {"elbow_flex": 107}}}])
    wm = SimpleNamespace(lock=threading.Lock(), job=job, last_poll=12.5)
    t = mp.telemetry(wm)
    assert wm.last_poll == 12.5
    assert t["phase"].startswith("Pushing H05") and t["last_move"]["error"] == {"elbow_flex": 7}


def test_the_benchmark_reads_speed_error_and_temperature_from_a_run_log(tmp_path):
    goal = {j: 2000 for j in mb.ARM_JOINTS}
    events = [{"t": 0.0, "calibration": {"arm": "left", "motion": "abc"}},
              {"t": 1.0, "call": {"cmd": "enable"}, "reply": {"ok": True, "pos": dict(goal)}},
              {"t": 3.0, "call": {"cmd": "move", "goal": dict(goal, elbow_flex=2200)},
               "reply": {"ok": True, "pos": dict(goal, elbow_flex=2207)}},
              {"t": 3.5, "call": {"cmd": "temps"}, "reply": {"ok": True, "temps": {"elbow_flex": 41}}},
              {"t": 4.0, "status": "Returning to rest"}]
    run = tmp_path / "20261216-000000-hu-left"
    run.mkdir()
    (run / "events.json").write_text(json.dumps(events))
    s = mb.run_stats(run)
    assert s["arm"] == "left" and s["motion"] == "abc" and s["moves"] == 1
    assert s["travel_speed_median"] == 100.0 and s["err_max"] == 7 and s["temp_max"] == 41 and s["stopped"] is None


def test_edit_and_save_applies_one_arm_with_the_typed_yes_and_keeps_a_version(ws, wstore):
    right_before = (ws / mp.FILES["right"]).read_bytes()
    path = ws / mp.FILES["left"]
    before = path.read_bytes()
    old = json.loads(before)["multi_joint"]["max_speed_raw_per_s"]
    with pytest.raises(ValueError, match="Not now"):
        mp.command(wstore, dict(action="apply", arm="left", changes=dict(travel_speed=old - 10), words="yes"),
                   SimpleNamespace(lock=threading.Lock(), job=SimpleNamespace(finished=False), reading=False))
    assert path.read_bytes() == before and not wstore.data["profiles"]          # nothing saved when not still
    with pytest.raises(ValueError, match="Not saved"):
        wstore.quick_apply("left", dict(travel_speed=old + 50), "yes", still)
    with pytest.raises(ValueError, match="Type your approval"):
        wstore.quick_apply("left", dict(travel_speed=old - 10), "", still)
    assert path.read_bytes() == before
    rec = wstore.quick_apply("left", dict(travel_speed=old - 10), "yes", still)
    new = json.loads(path.read_text())
    assert new["multi_joint"]["max_speed_raw_per_s"] == old - 10 and rec["changes"] == {"travel_speed": [old, old - 10]}
    assert "'yes'" in new["reviewed_by"][len(json.loads(before)["reviewed_by"]):]
    rec2 = wstore.quick_apply("left", dict(travel_speed=old), "yes", still)               # back up to the original
    assert rec2["profile"] == rec["profile"] and rec2["v"] == rec["v"] + 1
    assert json.loads(path.read_text())["multi_joint"]["max_speed_raw_per_s"] == old
    with pytest.raises(ValueError, match="already runs"):
        wstore.quick_apply("left", dict(travel_speed=old), "yes", still)
    assert (ws / mp.FILES["right"]).read_bytes() == right_before                      # the right arm untouched


def test_values_above_the_highest_approved_are_allowed_but_marked_not_tested(ws, wstore):
    """Operator, 2026-12-16: "remove the maximum limits". Only the motor server's own limits still refuse."""
    path = ws / mp.FILES["left"]
    old = json.loads(path.read_text())
    env = wstore.envelope("left")
    up = dict(servo_speed=env["servo_speed"] + 30, travel_speed=env["travel_speed"] + 20, acceleration=env["acceleration"] + 2)
    out = mp.validate("left", dict(mp.values_of(old), **up), env)
    assert {o["key"] for o in out if o["level"] == "outside"} == set(up) and out[-1]["level"] == "ok"
    rec = wstore.quick_apply("left", up, "yes", still)
    new = json.loads(path.read_text())
    assert new["multi_joint"]["servo_speed_raw"] == up["servo_speed"] and new["acceleration_raw"] == up["acceleration"]
    assert set(rec["changes"]) == set(up)
    for bad in (dict(acceleration=255), dict(servo_speed=361), dict(gripper_speed=151),
                dict(travel_speed=up["servo_speed"])):              # peak 1.5 x travel above the motor cap
        with pytest.raises(ValueError, match="Not saved"):
            wstore.quick_apply("left", bad, "yes", still)


def test_the_speed_sliders_group_the_settings_and_keep_the_servers_rules(ws):
    left = mp.read_live("left")[0]
    assert mp.group_factors(mp.values_of(left)) == dict(travel=1.0, accel=1, careful=1.0)
    v = mp.group_values(dict(travel=2.0, accel=3, careful=2.0), left)
    assert v == dict(travel_speed=200, servo_speed=300, stream_speed=200, acceleration=3, stream_accel=300, descend_speed=40,
                     gripper_speed=150)                       # gripper stays at the server's 150
    assert mp.group_values(dict(accel=5), left) == dict(acceleration=5, stream_accel=500)                 # other groups untouched
    for f in (dict(travel=0.5, accel=1, careful=0.5), dict(travel=2.4, accel=254, careful=3.0)):
        vals = dict(mp.values_of(left), **mp.group_values(f, left))
        assert not [o for o in mp.validate("left", vals) if o["level"] == "error"], f
    for bad in (dict(travel=3.0), dict(accel=7), dict(careful="fast")):
        with pytest.raises(ValueError):
            mp.group_values(bad, left)
    now = mp.hu_estimate(mp.values_of(left))
    assert now["total_s"] == 704
    fast = mp.hu_estimate(dict(mp.values_of(left), **v))
    assert now["other_s"] == fast["other_s"] and fast["motion_s"] < now["motion_s"] / 1.5


def test_slider_save_goes_through_the_same_checks(ws, wstore):
    path = ws / mp.FILES["left"]
    right_before = (ws / mp.FILES["right"]).read_bytes()
    p = mp.command(wstore, dict(action="groups_preview", arm="left", factors=dict(accel=3)))
    both = {"acceleration": [1, 3], "stream_accel": [100, 300]}
    assert p["changes"] == both and p["estimate"]["total_s"] < p["now"]["total_s"]
    assert not wstore.data["profiles"]                                      # a preview saves nothing
    wm = SimpleNamespace(lock=threading.Lock(), job=None, reading=False)
    import unittest.mock as um

    from scripts import web_motion
    with um.patch.object(web_motion, "other_arm_processes", lambda: []):
        r = mp.command(wstore, dict(action="groups_apply", arm="left", factors=dict(accel=3), words="yes"), wm)
    assert r["activated"]["changes"] == both and json.loads(path.read_text())["acceleration_raw"] == 3
    with um.patch.object(web_motion, "other_arm_processes", lambda: ["99 arm_server.py"]):
        with pytest.raises(ValueError, match="Not now"):
            mp.command(wstore, dict(action="groups_apply", arm="left", factors=dict(accel=5), words="yes"), wm)
    assert (ws / mp.FILES["right"]).read_bytes() == right_before
