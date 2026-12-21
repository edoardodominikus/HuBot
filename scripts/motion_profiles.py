"""Motion profiles for both SO-101 arms, read only and offline (2026-12-16, phase 1).

The live limits stay in so101_workspace/configs/motion.json (left) and configs/right/motion.json (right): the motor
server reads them once when it starts. This module

  * shows those values per arm, in counts and in degrees, with what each one controls,
  * keeps profiles (drafts) with every version, under outputs/integration/web_motion/motion_profiles/,
  * takes one baseline snapshot of both files the first time it runs and never writes it again,
  * validates a draft with the motor server's own checks (move_pose.check_profile, stream_motion.check_streaming,
    arm_server.check_grasp) and against the validated envelope (the approved values in each arm's file).

It never opens a serial port and never moves an arm. Approval flags are never editable here.

Phase 2 (operator: "yes do it that way", 2026-12-16): approval and activation. The operator types their approval for
one version of one arm (approve). Activation then, only for an approved version that passes the motor server's own
checks (the operator removed the editor's own maximum on 2026-12-16, "remove the maximum limits": a value above the
highest one approved before is allowed and marked as not tested yet), with the same motor calibration, no arm process running and no dashboard run active: backs up the arm's motion.json
(motion.json.bak-<time>-profile), writes only that version's values, appends the operator's words and the changes to
reviewed_by (" | " separated, as the robot-hardware-safety rules ask), checks the written file with the motor server's
own checks and puts the backup back if anything is wrong. The motor server reads motion.json when it starts, so the
next run uses it."""

import copy
import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
FILES = {"left": "configs/motion.json", "right": "configs/right/motion.json"}
ARMS = ("left", "right")
STORE_DIR = ROOT / "outputs/integration/web_motion/motion_profiles"
COUNTS_PER_TURN = 4096
DEG_PER_COUNT = 360.0 / COUNTS_PER_TURN
SMOOTHSTEP_PEAK = 1.5      # move_pose: peak speed of a whole arm move relative to its average
TICK_S = 0.1               # move_pose: whole arm moves are interpolated at 10 Hz
ACCEL_UNIT = 100           # the servo Acceleration register counts 100 counts/s^2 per unit (stream_motion.check_fast)
STATUSES = ("draft", "sim_tested", "physically_tested", "approved")
WORDS_MAX = 300
MAX_PROFILES, MAX_VERSIONS = 200, 500

# What the page shows. path: where the value is in motion.json. edit: a draft may change it. A parameter the
# controller does not have is listed with what really sets it (shared / fixed), never invented.
PARAMS = [
    dict(key="travel_speed", label="Maximum travel velocity (average of a move)", path=("multi_joint", "max_speed_raw_per_s"),
         unit="counts/s", edit=True, used="every whole arm move (smoothstep, peak 1.5 x this)"),
    dict(key="travel_peak", label="Peak of a travel move", derived="travel_speed", unit="counts/s",
         used="1.5 x the average (move_pose.SMOOTHSTEP_PEAK)"),
    dict(key="servo_speed", label="Motor side speed cap (Goal_Speed register)", path=("multi_joint", "servo_speed_raw"),
         unit="counts/s", edit=True, used="written into every arm motor at torque on"),
    dict(key="acceleration", label="Maximum acceleration (Acceleration register)", path=("acceleration_raw",),
         unit="register", scale=ACCEL_UNIT, scaled_unit="counts/s^2", edit=True,
         used="written into every arm motor at torque on; 0 would mean no limit and is refused"),
    dict(key="deceleration", label="Maximum deceleration", shared="acceleration",
         used="not separate: the motors brake with the same Acceleration register"),
    dict(key="align_speed", label="Precision alignment speed", shared="travel_speed",
         used="not separate: alignment moves are whole arm moves at the travel speed"),
    dict(key="descend_speed", label="Descending speed (contact checked)", path=("grasp", "descend_speed_raw_per_s"),
         unit="counts/s", edit=True, used="every contact checked step: lowering, hu pushes, grasp descents"),
    dict(key="push_speed", label="Contact checked pushing speed", shared="descend_speed",
         used="not separate: hu pushes use the descending speed"),
    dict(key="gripper_speed", label="Gripper speed", path=("grasp", "gripper_speed_raw"), unit="counts/s", edit=True,
         used="gripper open and close (the server allows at most 150)"),
    dict(key="stream_speed", label="Streaming trajectory speed", path=("streaming", "max_speed_raw_per_s"),
         unit="counts/s", edit=True, used="timed trajectories (traj); must stay under the motor cap / 1.2"),
    dict(key="stream_accel", label="Streaming acceleration", path=("streaming", "max_accel_raw_per_s2"),
         unit="counts/s^2", edit=True, used="timed trajectories"),
    dict(key="fast_speed", label="Fast live stream speed (teleoperation)", path=("streaming", "fast", "max_speed_raw_per_s"),
         unit="counts/s", used="teleoperation only, when streaming.fast is approved (read only here)"),
    dict(key="max_move", label="Maximum command increment (one move)", path=("multi_joint", "max_move_raw"),
         unit="counts", edit=True, used="longer moves are sent in pieces"),
    dict(key="settle_tolerance", label="Settling tolerance", path=("tracking_tolerance_raw",), unit="counts", edit=True,
         used="whole arm settle (unless a per joint value is set) and the gripper wait"),
    dict(key="settle_tolerance_joint", label="Per joint settling tolerance", path=("multi_joint", "settle_tolerance_raw"),
         unit="counts", used="overrides the settling tolerance for the joints named (read only here)"),
    dict(key="settle_timeout", label="Settling timeout", path=("settle_timeout_seconds",), unit="s", edit=True,
         used="how long a move may take to settle"),
    dict(key="interp_hz", label="Trajectory interpolation frequency (whole arm moves)", fixed=1 / TICK_S, unit="Hz",
         used="fixed by the controller (move_pose.TICK 0.1 s)"),
    dict(key="stream_hz", label="Streaming rates", path=("streaming", "rates_hz"), unit="Hz",
         used="the only rates the server accepts for streams (read only here)"),
]
BY_KEY = {p["key"]: p for p in PARAMS}
# Technical ceilings (not policy): what the registers can hold and the motor server accepts.
HIGHEST = dict(acceleration=254, servo_speed=360, gripper_speed=150)
HIGHEST_WHY = dict(acceleration="the Acceleration register holds 0..254", servo_speed="the motor server accepts 1..360",
                   gripper_speed="the motor server accepts 1..150")
EDITABLE = [p["key"] for p in PARAMS if p.get("edit")]
INTEGER = set(EDITABLE) - {"settle_timeout"}
LOWEST = dict(travel_speed=1, servo_speed=1, acceleration=1, descend_speed=1, gripper_speed=1, stream_speed=1,
              stream_accel=1, max_move=1, settle_tolerance=1, settle_timeout=0.5)


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _set(d, path, value):
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


def degrees(p, v):
    """°/s, ° or °/s² for a value in counts (None when the unit is not an angle)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    if p.get("unit") in ("counts/s", "counts", "counts/s^2"):
        return round(v * DEG_PER_COUNT, 2)
    if p.get("scaled_unit") == "counts/s^2":
        return round(v * p["scale"] * DEG_PER_COUNT, 2)
    return None


def read_live(arm):
    """(motion.json as loaded, sha256 of its bytes): what the motor server reads when it starts."""
    raw = (WS / FILES[arm]).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def values_of(profile):
    """{editable key: value} of a motion.json."""
    return {k: _get(profile, BY_KEY[k]["path"]) for k in EDITABLE}


def rows(profile):
    """[dict(key, label, unit, value, degrees, edit, used)] for every parameter of one motion.json."""
    out = []
    for p in PARAMS:
        if "derived" in p:
            base = _get(profile, BY_KEY[p["derived"]]["path"])
            v = None if base is None else base * SMOOTHSTEP_PEAK
        elif "shared" in p:
            v = _get(profile, BY_KEY[p["shared"]]["path"])
        elif "fixed" in p:
            v = p["fixed"]
        else:
            v = _get(profile, p["path"])
        q = BY_KEY.get(p.get("shared")) or p
        out.append(dict(key=p["key"], label=p["label"], unit=q.get("unit"), value=v, degrees=degrees(q, v),
                        scaled=None if not q.get("scale") or not isinstance(v, (int, float)) else v * q["scale"],
                        scaled_unit=q.get("scaled_unit"), edit=bool(p.get("edit")), used=p["used"],
                        kind="shared" if "shared" in p else "fixed" if "fixed" in p else "derived" if "derived" in p
                        else "setting" if p.get("edit") else "read only"))
    return out


def candidate(arm, values, base=None):
    """The arm's motion.json with the draft's values put in (a copy; nothing is written)."""
    prof = copy.deepcopy(base if base is not None else read_live(arm)[0])
    for k, v in values.items():
        if k in EDITABLE and v is not None:
            _set(prof, BY_KEY[k]["path"], v)
    return prof


def _server_checks():
    """The motor server's own validators, imported without opening any port."""
    path = str(WS / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)
    import arm_server       # noqa: E402  (imports only; main() is not run)
    import move_pose
    import stream_motion
    assert move_pose.SMOOTHSTEP_PEAK == SMOOTHSTEP_PEAK and move_pose.TICK == TICK_S
    return move_pose.check_profile, stream_motion.check_streaming, arm_server.check_grasp


def validate(arm, values, envelope=None, base=None):
    """[dict(level, key, text)] for one arm: level 'error' (the server would refuse it, or it is not a valid value),
    'outside' (above the highest value approved before on this arm: allowed since the operator's "remove the maximum
    limits", 2026-12-16, but shown as not tested yet), 'note' (consistency remarks) or
    'ok'. envelope: {key: value} of the approved operating values (default: the arm's file as it is now)."""
    live = read_live(arm)[0] if base is None else base
    env = values_of(live) if envelope is None else envelope
    out = []
    add = lambda level, key, text: out.append(dict(level=level, key=key, text=text))
    unknown = set(values) - set(EDITABLE)
    for k in sorted(unknown):
        add("error", k, f"{k} is not a setting a profile may change")
    for k, v in values.items():
        if k not in EDITABLE:
            continue
        if k in INTEGER and (type(v) is not int):
            add("error", k, f"{BY_KEY[k]['label']} must be a whole number")
            continue
        if k not in INTEGER and (type(v) not in (int, float) or isinstance(v, bool)):
            add("error", k, f"{BY_KEY[k]['label']} must be a number")
            continue
        if v < LOWEST[k]:
            add("error", k, f"{BY_KEY[k]['label']} must be at least {LOWEST[k]}")
        elif k in HIGHEST and v > HIGHEST[k]:
            add("error", k, f"{BY_KEY[k]['label']} must be at most {HIGHEST[k]} ({HIGHEST_WHY[k]})")
        elif env.get(k) is not None and v > env[k]:
            add("outside", k, f"{BY_KEY[k]['label']} {v} is above the highest value approved before on the {arm} arm "
                              f"({env[k]}): not tested yet, watch the first run")
    if any(o["level"] == "error" for o in out):
        return out
    prof = candidate(arm, values, live)
    check_profile, check_streaming, check_grasp = _server_checks()
    try:
        calibration = json.loads((WS / prof["calibration_file"]).read_text())
        check_profile(prof, calibration)
        if prof.get("streaming") is not None:
            check_streaming(prof)
        if (prof.get("grasp") or {}).get("approved") is True:
            check_grasp(prof)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        add("error", None, f"the motor server would refuse this profile: {exc}")
        return out
    v = {k: _get(prof, BY_KEY[k]["path"]) for k in EDITABLE}
    acc = v["acceleration"] * ACCEL_UNIT
    add("note", "acceleration",
        f"the motors accelerate at most {acc} counts/s^2 ({acc * DEG_PER_COUNT:.0f} deg/s^2): a move only reaches "
        f"{v['travel_speed']} counts/s on average when it lasts at least {6 * v['travel_speed'] / acc:.1f} s "
        "(smoothstep peak acceleration is 6 x average / duration); shorter moves take longer than planned")
    if v["descend_speed"] > v["travel_speed"]:
        add("note", "descend_speed", "the descending speed is above the travel speed: the server uses the lower one")
    if v["travel_speed"] * SMOOTHSTEP_PEAK > v["servo_speed"] * 0.95:
        add("note", "servo_speed", f"a travel move peaks at {v['travel_speed'] * SMOOTHSTEP_PEAK:.0f} counts/s, within 5 % "
                                   f"of the motor cap {v['servo_speed']}: the motors may lag at the peak")
    if not any(o["level"] == "error" for o in out):
        add("ok", None, f"{arm} arm: the motor server's checks pass" + (
            "" if any(o["level"] == "outside" for o in out) else " and every value was approved before"))
    return out


# Speed groups for the page's sliders (operator, 2026-12-16: "group them into a few and use amplifier ... a bar that i can
# drag"). x1 is the speeds used on 2026-12-16 (left arm: travel 100, motor cap 150, streaming 100, acceleration 1,
# lowering 20, gripper 100). Each group changes only its own keys; everything else in motion.json stays.
GROUPS = [
    dict(key="travel", label="Moves in the air", help="travel speed, the motor speed cap (kept at 1.5 x travel) and "
         "streaming (glide)", lo=0.5, hi=2.4, step=0.1, ref=dict(travel_speed=100, servo_speed=150, stream_speed=100)),
    dict(key="accel", label="Acceleration", help="how quickly every move gets up to speed and brakes (motor register, "
         "1 = 100 counts/s^2; LeRobot's own default is 254)", stops=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 254],
         ref=dict(acceleration=1)),
    dict(key="careful", label="Careful moves", help="lowering until touch, hu pushes (contact checked) and the gripper",
         lo=0.5, hi=3.0, step=0.1, ref=dict(descend_speed=20, gripper_speed=100)),
]
# Where the time went in the 21:20 hu push of 10 tiles on the left arm (run 20261216-212029-hu-left, 704 s): 58 moves in
# the air (median 64 counts), 57 careful moves (median 42 counts), and 432 s of everything else (settling with sag
# corrections, 127 temperature reads, cameras, planning), which the speed settings do not change.
HU_REF = dict(total=704.0, n_travel=58, d_travel=64, n_slow=57, d_slow=42)


def group_factors(values):
    """{group: factor} that the arm's values correspond to (from each group's first key)."""
    out = {}
    for g in GROUPS:
        k, r = next(iter(g["ref"].items()))
        out[g["key"]] = values.get(k, r) if "stops" in g else round(values.get(k, r) / r, 2)
    return out


def group_values(factors, profile=None):
    """{key: value} for the factors given ({group: factor}; a missing group is not changed). profile: the arm's
    motion.json, for the limits that depend on settings the sliders do not change (teleoperation speed)."""
    out = {}
    for g in GROUPS:
        f = factors.get(g["key"])
        if f is None:
            continue
        if type(f) not in (int, float) or isinstance(f, bool):
            raise ValueError(f"{g['label']}: expected a number")
        if "stops" in g:
            if f not in g["stops"]:
                raise ValueError(f"{g['label']}: one of {g['stops']}")
            out["acceleration"] = int(f)
            # trajectories: the same acceleration as the motors (1 register = 100 counts/s^2; the server allows 2000
            # and wants teleoperation's own acceleration to be at least this)
            fast = _get(profile or {}, ("streaming", "fast", "max_accel_raw_per_s2"))
            out["stream_accel"] = min(2000, int(f) * ACCEL_UNIT, fast if isinstance(fast, int) else 2000)
            continue
        if not g["lo"] - 1e-9 <= f <= g["hi"] + 1e-9:
            raise ValueError(f"{g['label']}: between x{g['lo']} and x{g['hi']}")
        for k, r in g["ref"].items():
            out[k] = max(1, round(r * f))
    if "travel_speed" in out:              # the server needs 1.5 x travel <= motor cap and 1.2 x streaming <= motor cap
        out["servo_speed"] = min(HIGHEST["servo_speed"], max(out["servo_speed"], math.ceil(SMOOTHSTEP_PEAK * out["travel_speed"])))
        out["stream_speed"] = min(out["stream_speed"], int(out["servo_speed"] / 1.2))
        fast = _get(profile or {}, ("streaming", "fast", "max_speed_raw_per_s"))
        if isinstance(fast, int):           # the server keeps teleoperation's own speed at or above streaming's
            out["stream_speed"] = min(out["stream_speed"], fast)
    if "gripper_speed" in out:
        out["gripper_speed"] = min(out["gripper_speed"], HIGHEST["gripper_speed"])
    return out


def _move_s(dist, avg, cap, accel_reg):
    """Rough time of one move: the planned smoothstep (1.5 x dist / avg) or what the motors' acceleration and speed cap
    allow, whichever is longer."""
    a = accel_reg * ACCEL_UNIT
    motors = dist / cap + cap / a if dist >= cap * cap / a else 2 * math.sqrt(dist / a)
    return max(SMOOTHSTEP_PEAK * dist / avg, motors)


def hu_estimate(values):
    """Rough seconds for the 21:20 hu push (10 tiles) with these values. Only the motion part scales."""
    h = HU_REF

    def motion(v):
        cap = v["servo_speed"]
        return (h["n_travel"] * _move_s(h["d_travel"], v["travel_speed"], cap, v["acceleration"]) +
                h["n_slow"] * _move_s(h["d_slow"], min(v["descend_speed"], v["travel_speed"]), cap, v["acceleration"]))
    ref = dict(travel_speed=100, servo_speed=150, acceleration=1, descend_speed=20)
    rest = h["total"] - motion(ref)
    return dict(total_s=round(rest + motion(values)), motion_s=round(motion(values)), other_s=round(rest),
                reference_s=h["total"])


def compatibility(arm):
    """What a profile version was made against: the arm's motion.json and motor calibration file hashes."""
    live, sha = read_live(arm)
    try:
        cal = hashlib.sha256((WS / live["calibration_file"]).read_bytes()).hexdigest()[:16]
    except (OSError, KeyError):
        cal = None
    return dict(motion_sha=sha[:16], calibration_file=live.get("calibration_file"), calibration_sha=cal)


class Store:
    """Profiles with every version, kept in STORE_DIR/profiles.json. Versions are never changed after they are saved;
    the baseline is written once and never again."""

    def __init__(self, folder=None):
        self.dir = Path(folder or STORE_DIR)
        self.file = self.dir / "profiles.json"
        self.lock = threading.Lock()
        with self.lock:
            self.data = self._load()
            self._baseline()

    # disk --------------------------------------------------------------------------------------------------
    def _load(self):
        try:
            d = json.loads(self.file.read_text())
        except (OSError, ValueError):
            d = {}
        d.setdefault("profiles", {})
        d.setdefault("next", 1)
        return d

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1) + "\n")
        os.replace(tmp, self.file)

    def _baseline(self):
        if "baseline" in self.data:
            return
        arms = {}
        for arm in ARMS:
            live, sha = read_live(arm)
            arms[arm] = dict(values=values_of(live), file=FILES[arm], sha256=sha, full=live)
        self.data["baseline"] = dict(id="baseline", name="Original configuration", time=_now(), arms=arms,
                                     note="Snapshot of both motion.json files when the profile editor first ran. "
                                          "Never written again.")
        snap = self.dir / "baseline"
        snap.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:            # the files themselves, byte for byte
            (snap / f"{arm}_motion.json").write_bytes((WS / FILES[arm]).read_bytes())
        self._save()

    # views ---------------------------------------------------------------------------------------------------
    def envelope(self, arm):
        """Validated operating envelope, per value the higher of the original (baseline) and the arm's motion.json now.
        Activating a slower profile does not shrink it, and a limit the operator raised in motion.json later counts.
        Since 2026-12-16 ("remove the maximum limits") it no longer blocks anything: a value above it is marked as not
        tested yet."""
        base = self.data["baseline"]["arms"][arm]["values"]
        live = values_of(read_live(arm)[0])
        return {k: max(v for v in (base.get(k), live.get(k)) if v is not None) if (base.get(k), live.get(k)) != (None, None)
                else None for k in set(base) | set(live)}

    def active(self):
        """{arm: dict(sha, profile, version)}: which saved version (if any) equals the arm's file now."""
        out = {}
        for arm in ARMS:
            live, sha = read_live(arm)
            now = values_of(live)
            hits = ["Original configuration"] if self.data["baseline"]["arms"][arm]["values"] == now else []
            for pid, p in self.data["profiles"].items():
                hits += [f"{p['name']} v{ver['v']}" for ver in p["versions"] if ver["values"].get(arm) == now]
            out[arm] = dict(sha=sha[:16], matches=hits, values=now)
        return out

    def summary(self):
        base = self.data["baseline"]
        return dict(baseline=dict(time=base["time"], arms={a: dict(values=v["values"], sha=v["sha256"][:16])
                                                           for a, v in base["arms"].items()}),
                    profiles=[dict(id=p["id"], name=p["name"], created=p["created"],
                                   latest=p["versions"][-1]["v"], status=p["versions"][-1]["status"],
                                   arms=sorted(p["versions"][-1]["values"]), time=p["versions"][-1]["time"])
                              for p in self.data["profiles"].values()])

    def get(self, pid, v=None):
        if pid == "baseline":
            b = self.data["baseline"]
            return dict(id="baseline", name=b["name"], v=0, time=b["time"], status="approved",
                        values={a: x["values"] for a, x in b["arms"].items()})
        p = self._profile(pid)
        ver = p["versions"][-1] if v is None else next((x for x in p["versions"] if x["v"] == v), None)
        if ver is None:
            raise ValueError(f"{pid} has no version {v}")
        return dict(ver, id=pid, name=p["name"], versions=[(x["v"], x["status"], x["time"]) for x in p["versions"]])

    def _profile(self, pid):
        if pid not in self.data["profiles"]:
            raise ValueError("No such profile")
        return self.data["profiles"][pid]

    # changes -------------------------------------------------------------------------------------------------
    def _version(self, values, note, status="draft", parent=None):
        checked = {arm: validate(arm, vals, self.envelope(arm)) for arm, vals in values.items()}
        return dict(time=_now(), values=values, status=status, note=note, parent=parent,
                    compatibility={arm: compatibility(arm) for arm in values}, validation=checked,
                    differences={arm: diff(self.envelope(arm), vals) for arm, vals in values.items()})

    def create(self, name, source="live"):
        """New profile from the files as they are now ('live') or from the baseline ('baseline')."""
        with self.lock:
            if len(self.data["profiles"]) >= MAX_PROFILES:
                raise ValueError("Too many profiles")
            pid = f"p{self.data['next']}"
            self.data["next"] += 1
            vals = ({a: values_of(read_live(a)[0]) for a in ARMS} if source == "live" else
                    {a: dict(x["values"]) for a, x in self.data["baseline"]["arms"].items()})
            ver = dict(self._version(vals, f"created from the {source} configuration"), v=1)
            self.data["profiles"][pid] = dict(id=pid, name=_name(name), created=ver["time"], versions=[ver])
            self._save()
            return pid

    def duplicate(self, pid, name):
        src = self.get(pid)
        with self.lock:
            nid = f"p{self.data['next']}"
            self.data["next"] += 1
            ver = dict(self._version(copy.deepcopy(src["values"]), f"duplicate of {pid} v{src['v']}",
                                     parent=[pid, src["v"]]), v=1)
            self.data["profiles"][nid] = dict(id=nid, name=_name(name), created=ver["time"], versions=[ver])
            self._save()
            return nid

    def rename(self, pid, name):
        with self.lock:
            self._profile(pid)["name"] = _name(name)
            self._save()

    def save_draft(self, pid, changes, arm):
        """New draft version: changes {key: value} applied to 'left', 'right' or 'both' (each arm on its own values,
        validated against its own envelope). Approval flags and anything not in EDITABLE are refused."""
        if arm not in ("left", "right", "both"):
            raise ValueError("Arm must be left, right or both")
        bad = set(changes) - set(EDITABLE)
        if bad:
            raise ValueError("Not a setting a profile may change: " + ", ".join(sorted(map(str, bad))))
        with self.lock:
            p = self._profile(pid)
            if len(p["versions"]) >= MAX_VERSIONS:
                raise ValueError("Too many versions")
            last = p["versions"][-1]
            vals = copy.deepcopy(last["values"])
            for a in (ARMS if arm == "both" else (arm,)):
                vals.setdefault(a, values_of(read_live(a)[0])).update(changes)
            ver = dict(self._version(vals, f"edited ({arm}): " + ", ".join(f"{k}={v}" for k, v in changes.items()),
                                     parent=[pid, last["v"]]), v=last["v"] + 1)
            p["versions"].append(ver)
            self._save()
            return ver["v"]

    def restore_original(self, pid):
        """New draft version with the baseline values (the baseline itself is untouched)."""
        base = {a: dict(x["values"]) for a, x in self.data["baseline"]["arms"].items()}
        with self.lock:
            p = self._profile(pid)
            ver = dict(self._version(base, "restored the original configuration", parent=["baseline", 0]),
                       v=p["versions"][-1]["v"] + 1)
            p["versions"].append(ver)
            self._save()
            return ver["v"]

    def rollback(self, pid):
        """New draft version copying the latest earlier version that was physically tested or approved."""
        with self.lock:
            p = self._profile(pid)
            good = [x for x in p["versions"][:-1] if x["status"] in ("physically_tested", "approved")]
            if not good:
                raise ValueError("This profile has no earlier physically tested or approved version to go back to")
            src = good[-1]
            ver = dict(self._version(copy.deepcopy(src["values"]), f"rolled back to v{src['v']}", parent=[pid, src["v"]]),
                       v=p["versions"][-1]["v"] + 1)
            p["versions"].append(ver)
            self._save()
            return ver["v"]

    def _ready(self, pid, v, arm):
        """(profile, version) when this arm's values in that version may be approved or activated, else ValueError."""
        if arm not in ARMS:
            raise ValueError("Approve and activate one arm at a time (left or right)")
        if pid == "baseline":
            raise ValueError("To go back to the original values, make a profile from the original (New from original), "
                             "then approve and activate it")
        p = self._profile(pid)
        ver = next((x for x in p["versions"] if x["v"] == v), None)
        if ver is None:
            raise ValueError(f"{p['name']} has no version {v}")
        if arm not in ver["values"]:
            raise ValueError(f"{p['name']} v{v} has no values for the {arm} arm")
        checked = validate(arm, ver["values"][arm], self.envelope(arm))
        errors = [o["text"] for o in checked if o["level"] == "error"]
        if errors:
            raise ValueError("Not allowed: " + "; ".join(errors))
        now, then = compatibility(arm)["calibration_sha"], ver["compatibility"].get(arm, {}).get("calibration_sha")
        if now != then:
            raise ValueError(f"The {arm} arm's motor calibration changed since this version was saved: save it again")
        return p, ver

    def approve(self, pid, v, arm, words):
        """Record the operator's typed approval for one version of one arm. Changes nothing on the arm."""
        words = " ".join(str(words or "").split())
        if not 3 <= len(words) <= WORDS_MAX or not words.isprintable() or "|" in words:
            raise ValueError(f"Type your approval in 3 to {WORDS_MAX} characters (no '|')")
        with self.lock:
            p, ver = self._ready(pid, v, arm)
            ver.setdefault("approvals", {})[arm] = dict(words=words, time=_now())
            ver["status"] = "approved"
            self.data.setdefault("history", []).append(dict(time=_now(), what="approve", profile=pid, v=v, arm=arm,
                                                           words=words))
            self._save()
        return dict(profile=p["name"], v=v, arm=arm)

    def activate(self, pid, v, arm, busy=None):
        """Write an approved version's values into the arm's motion.json (see the module notes). busy: callable that
        returns why an arm may be moving now (None when every arm is still and no run is active)."""
        reason = busy() if busy is not None else "the arm process check is missing"
        if reason:
            raise ValueError(f"Not now: {reason}. Activate only while both arms are still and no run is active")
        with self.lock:
            p, ver = self._ready(pid, v, arm)
            ok = (ver.get("approvals") or {}).get(arm)
            if not ok:
                raise ValueError(f"{p['name']} v{v} is not approved for the {arm} arm: type your approval first")
            path = WS / FILES[arm]
            raw = path.read_bytes()
            live = json.loads(raw)
            vals = ver["values"][arm]
            changes = {k: [_get(live, BY_KEY[k]["path"]), vals[k]] for k in EDITABLE
                       if k in vals and _get(live, BY_KEY[k]["path"]) != vals[k]}
            if not changes:
                raise ValueError(f"The {arm} arm already runs with these values")
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup = path.with_name(f"{path.name}.bak-{stamp}-profile")
            n = 1
            while backup.exists():
                n += 1
                backup = path.with_name(f"{path.name}.bak-{stamp}-{n}-profile")
            prof = candidate(arm, vals, live)
            said = ", ".join(f"{'.'.join(BY_KEY[k]['path'])} {a} -> {b}" for k, (a, b) in changes.items())
            prof["reviewed_by"] = (str(live.get("reviewed_by") or "") + f" | {time.strftime('%Y-%m-%d %H:%M')} operator "
                                   f"approved in the dashboard motion profile editor: '{ok['words']}' ({ok['time']}). "
                                   f"Activated profile '{p['name']}' v{v}: {said}. Backup {backup.name}.")
            reason = busy()                        # again, right before writing
            if reason:
                raise ValueError(f"Not now: {reason}. Activate only while both arms are still and no run is active")
            with open(backup, "xb") as f:          # never overwrite a backup
                f.write(raw)
            tmp = path.with_name(f".{path.name}.profile-tmp")
            tmp.write_text(json.dumps(prof, indent=2) + "\n")
            os.replace(tmp, path)
            try:
                written = json.loads(path.read_text())
                check_profile, check_streaming, check_grasp = _server_checks()
                check_profile(written, json.loads((WS / written["calibration_file"]).read_text()))
                if written.get("streaming") is not None:
                    check_streaming(written)
                if (written.get("grasp") or {}).get("approved") is True:
                    check_grasp(written)
                back = copy.deepcopy(written)
                for k, (old, _) in changes.items():
                    _set(back, BY_KEY[k]["path"], old)
                back["reviewed_by"] = live.get("reviewed_by")
                if back != live:
                    raise ValueError("something other than the profile's values changed")
                if {k: _get(written, BY_KEY[k]["path"]) for k in vals} != dict(vals):
                    raise ValueError("the written values differ from the profile")
            except Exception as exc:
                path.write_bytes(raw)              # put the original back, byte for byte
                raise ValueError(f"Activation undone, motion.json is as before: {exc}") from None
            rec = dict(time=_now(), what="activate", profile=pid, v=v, arm=arm, words=ok["words"], changes=changes,
                       backup=str(backup), sha=hashlib.sha256(path.read_bytes()).hexdigest()[:16])
            self.data.setdefault("history", []).append(rec)
            self._save()
            return rec

    QUICK = "Website speed edits"

    def quick_apply(self, arm, changes, words, busy=None):
        """The page's Edit, Save: one arm's changed values on top of its motion.json now, kept as a new version of the
        profile QUICK, approved with the operator's typed words and activated, all with the same checks as the separate
        steps. Nothing is saved when the arm is not still (so the operator simply presses Save again)."""
        if arm not in ARMS:
            raise ValueError("Pick the left or the right arm")
        if not isinstance(changes, dict) or not changes:
            raise ValueError("Nothing changed")
        bad = set(changes) - set(EDITABLE)
        if bad:
            raise ValueError("Not a setting a profile may change: " + ", ".join(sorted(map(str, bad))))
        reason = busy() if busy is not None else "the arm process check is missing"
        if reason:
            raise ValueError(f"Not now: {reason}. Save again when both arms are still and no run is active")
        live = values_of(read_live(arm)[0])
        changes = {k: v for k, v in changes.items() if live.get(k) != v}
        if not changes:
            raise ValueError(f"The {arm} arm already runs with these values")
        problems = [o["text"] for o in validate(arm, dict(live, **changes), self.envelope(arm)) if o["level"] == "error"]
        if problems:
            raise ValueError("Not saved: " + "; ".join(problems))
        quick = [p for p in self.data["profiles"].values() if p["name"].startswith(self.QUICK)]
        pid = next((p["id"] for p in reversed(quick) if len(p["versions"]) < MAX_VERSIONS), None) \
            or self.create(self.QUICK + (f" {len(quick) + 1}" if quick else ""), "live")
        v = self.save_draft(pid, dict(live, **changes), arm)
        self.approve(pid, v, arm, words)
        return self.activate(pid, v, arm, busy)

    def export(self, pid):
        p = self.get(pid)
        return dict(format="hubot-motion-profile/1", name=p["name"], exported=_now(), source=[p["id"], p["v"]],
                    values=p["values"])

    def import_(self, doc):
        """A new draft profile from an exported document. Treated as data: unknown keys are refused."""
        if not isinstance(doc, dict) or doc.get("format") != "hubot-motion-profile/1":
            raise ValueError("Not a HuBot motion profile export")
        if set(doc) - {"format", "name", "exported", "source", "values"}:
            raise ValueError("Unknown fields in the import")
        vals = doc.get("values")
        if not isinstance(vals, dict) or not vals or set(vals) - set(ARMS):
            raise ValueError("The import must give values for the left and/or right arm")
        for arm, v in vals.items():
            if not isinstance(v, dict) or set(v) - set(EDITABLE):
                raise ValueError(f"{arm}: only these settings may be imported: {', '.join(EDITABLE)}")
        with self.lock:
            pid = f"p{self.data['next']}"
            self.data["next"] += 1
            ver = dict(self._version(copy.deepcopy(vals), "imported"), v=1)
            self.data["profiles"][pid] = dict(id=pid, name=_name(doc.get("name") or "Imported"), created=ver["time"],
                                              versions=[ver])
            self._save()
            return pid


def diff(a, b):
    """{key: [a, b]} where two value sets differ."""
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def compare(store, x, y):
    """Per arm differences between two (profile id, version) pairs ('live' = the files now)."""
    def vals(ref):
        if ref[0] == "live":
            return {a: values_of(read_live(a)[0]) for a in ARMS}
        return store.get(ref[0], ref[1])["values"]
    va, vb = vals(x), vals(y)
    return {a: diff(va.get(a, {}), vb.get(a, {})) for a in ARMS if a in va or a in vb}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _name(name):
    name = str(name or "").strip()
    if not 0 < len(name) <= 60:
        raise ValueError("A profile name is 1 to 60 characters")
    return name


_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def service():
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = Store()
        return _SERVICE


def telemetry(web_motion):
    """What the running job is doing, from what the dashboard already holds: no motor bus access, and the control
    heartbeat (last_poll) is not touched."""
    if web_motion is None:
        return dict(state="off", text="Start the dashboard with --web-motion")
    with web_motion.lock:
        j = web_motion.job
    if j is None:
        return dict(state="idle", text="No run since the dashboard started")
    events = list(getattr(j, "events", [])[-400:])
    last = next((x for x in reversed(events) if (x.get("call") or {}).get("cmd") == "move"), None)
    status = next((x["status"] for x in reversed(events) if isinstance(x.get("status"), str)), "")
    out = dict(state="running" if not j.finished else "finished", arm=getattr(j, "arm", None),
               mode=getattr(j, "mode", None), phase=status[:160], torque_on=bool(getattr(j, "torque_on", False)))
    hello = getattr(getattr(j, "client", None), "hello", None) or {}
    out["server_limits"] = dict(grasp=hello.get("grasp"), streaming=hello.get("streaming"))
    if last is not None:
        c, r = last["call"], last.get("reply") or {}
        goal, pos = c.get("goal") or {}, r.get("pos") or {}
        out["last_move"] = dict(speed=c.get("speed"), contact=bool(c.get("contact")),
                                error={k: pos[k] - goal[k] for k in goal if k in pos})
    prog = getattr(j, "progress", None)
    if prog is not None:
        try:
            out["progress"] = prog.view(j.finished)
        except Exception:      # display only
            pass
    return out


def view(store, telemetry=None):
    """Everything the page shows (GET, read only)."""
    out = dict(arms={}, groups=GROUPS, active=store.active(), summary=store.summary(), statuses=STATUSES, editable=EDITABLE,
               deg_per_count=DEG_PER_COUNT,
               history=store.data.get("history", [])[-20:],
               activation=("Activate writes one approved version into one arm's motion.json: it backs the file up, "
                           "writes only the profile's values, adds your approval words to reviewed_by and checks the "
                           "file with the motor server's own checks. Only while both arms are still and no run is "
                           "active, only within the motor server's own limits, and only with the same motor "
                           "calibration. Values above the highest approved before are allowed and marked as not "
                           "tested yet. The next run uses it. Remembered wrist corrections are kept per motion.json, "
                           "so the next run measures them again. Saving or approving never changes motion.json."))
    for arm in ARMS:
        live, sha = read_live(arm)
        out["arms"][arm] = dict(rows=rows(live), factors=group_factors(values_of(live)), sha=sha[:16], file=FILES[arm], envelope=store.envelope(arm),
                                approvals={k: _get(live, p) for k, p in (("multi_joint", ("multi_joint", "approved")),
                                                                         ("grasp", ("grasp", "approved")),
                                                                         ("streaming", ("streaming", "approved")),
                                                                         ("fast", ("streaming", "fast", "approved")),
                                                                         ("servo_gains", ("servo_gains", "approved")))})
    if telemetry is not None:
        out["telemetry"] = telemetry
    return out


def arm_busy(web_motion):
    """Why an arm may be moving or its motor bus is in use now, or None."""
    if web_motion is not None:
        with web_motion.lock:
            j = web_motion.job
            if j is not None and (not j.finished or getattr(j, "torque_on", False)):
                return "a dashboard run is active"
            if getattr(web_motion, "reading", False):
                return "an arm is being read"
    from scripts.web_motion import other_arm_processes
    procs = other_arm_processes()
    for arm, hold in getattr(web_motion, "holds", {}).items():
        if hold.active:
            return f"the motors hold the {arm} arm at its default position, press Fold and torque off first"
    feedback = getattr(web_motion, "twin_feedback", None)
    if feedback is not None:
        procs = feedback.busy(procs)      # the website's own idle readers only read joint positions, torque stays off
    return ("an arm process is running: " + " | ".join(procs)[:200]) if procs else None


def command(store, body, web_motion=None):
    """POST actions of the profile editor: files under STORE_DIR only."""
    if not isinstance(body, dict) or not isinstance(body.get("action"), str):
        raise ValueError("Expected an action")
    a = body["action"]
    if a == "create":
        return dict(id=store.create(body.get("name"), body.get("source", "live")))
    if a == "duplicate":
        return dict(id=store.duplicate(body.get("id"), body.get("name")))
    if a == "rename":
        store.rename(body.get("id"), body.get("name"))
        return dict(ok=True)
    if a == "save":
        ch = body.get("changes")
        if not isinstance(ch, dict) or not ch:
            raise ValueError("Expected changes")
        return dict(v=store.save_draft(body.get("id"), ch, body.get("arm")))
    if a == "load":
        return dict(profile=store.get(body.get("id"), body.get("v")))
    if a == "compare":
        x, y = body.get("a"), body.get("b")
        if not (isinstance(x, list) and isinstance(y, list) and len(x) == len(y) == 2):
            raise ValueError("Compare needs two [id, version] pairs")
        return dict(differences=compare(store, x, y))
    if a == "validate":
        arm, vals = body.get("arm"), body.get("values")
        if arm not in ARMS or not isinstance(vals, dict):
            raise ValueError("Expected an arm and values")
        return dict(validation=validate(arm, vals, store.envelope(arm)))
    if a == "export":
        return dict(document=store.export(body.get("id")))
    if a == "import":
        return dict(id=store.import_(body.get("document")))
    if a == "restore":
        return dict(v=store.restore_original(body.get("id")))
    if a == "rollback":
        return dict(v=store.rollback(body.get("id")))
    if a in ("groups_preview", "groups_apply"):
        arm, factors = body.get("arm"), body.get("factors")
        if arm not in ARMS or not isinstance(factors, dict):
            raise ValueError("Expected an arm and the slider values")
        prof = read_live(arm)[0]
        live = values_of(prof)
        new = group_values(factors, prof)
        changes = {k: v for k, v in new.items() if live.get(k) != v}
        if a == "groups_apply":
            return dict(activated=store.quick_apply(arm, changes, body.get("words"), lambda: arm_busy(web_motion)))
        vals = dict(live, **new)
        return dict(changes={k: [live.get(k), v] for k, v in changes.items()},
                    validation=validate(arm, vals, store.envelope(arm)), estimate=hu_estimate(vals),
                    now=hu_estimate(live))
    if a == "apply":
        return dict(activated=store.quick_apply(body.get("arm"), body.get("changes"), body.get("words"),
                                                lambda: arm_busy(web_motion)))
    if a == "approve":
        return store.approve(body.get("id"), body.get("v"), body.get("arm"), body.get("words"))
    if a == "activate":
        return dict(activated=store.activate(body.get("id"), body.get("v"), body.get("arm"), lambda: arm_busy(web_motion)))
    if a == "mark":
        raise ValueError("Simulation and physical test results are not recorded from the page yet")
    raise ValueError("Unknown action")
