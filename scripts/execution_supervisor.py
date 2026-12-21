"""One table, one arm in motion. No bus discovery, enable, release or browser arming.

The local commissioning process must provide a reviewed joint trajectory, an
independent hardware stop and a continuous safety feed. A preview, raw joint
audit, strategy result or camera detection cannot constitute an authorization.
Do not run a second serial reader on a bus owned by arm_server.
"""

import hashlib
import json
import math
import secrets
import threading
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

ARMS = ("left", "right")
AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = (*AXES, "gripper")
STAGES = ("approach", "grab", "place")
CHECKS = (
    "workspace_clear",
    "operator_present",
    "stop_available",
    "camera_fresh",
    "transforms_verified",
    "swept_clear",
    "arm_permitted",
    "global_permitted",
    "other_parked",
    "tracking_ok",
    "load_ok",
    "temperature_ok",
    "observation_valid",
    "hardware_watchdog",
    "destination_clear",
    "controller_identities_verified",
    "both_pose_surveys_verified",
    "gripper_geometry_verified",
    "camera_alignment_verified",
)
# One locally reviewed trajectory per commissioning authorization. In particular,
# hovering commits neither a descent nor a return path through an unseen area.
ACTION_CHECKS = {
    "joint": ("joint_mapping_verified", "supported_free_space"),
    "park": ("joint_mapping_verified", "park_endpoint_verified"),
    "cartesian": ("cartesian_verified", "free_space_verified"),
    "approach": ("cartesian_verified", "target_registered", "hover_clear"),
    "descent": (
        "cartesian_verified",
        "hover_verified",
        "wrist_alignment",
        "finger_clearance",
        "contact_monitor",
    ),
    "closure": (
        "descent_verified",
        "wrist_alignment",
        "finger_clearance",
        "jaw_limits_verified",
        "grip_feedback",
    ),
    "lift": ("cartesian_verified", "grip_verified", "payload_clear"),
    "retreat": ("cartesian_verified", "payload_accounted", "retreat_clear"),
}


def required_checks(action):
    if action is None:
        return CHECKS
    # For an isolated joint test, the measured joint and conservative whole
    # robot envelope replace a fitted Cartesian camera transform. The observer,
    # peer, stop, load, tracking, watchdog and full swept clearance remain mandatory.
    base = tuple(
        k
        for k in CHECKS
        if k
        not in (
            "both_pose_surveys_verified",
            "transforms_verified",
            "gripper_geometry_verified",
            "camera_alignment_verified",
        )
    )
    geometry = (
        ("bounded_envelope_verified",)
        if action == "joint"
        else (
            "transforms_verified",
            "gripper_geometry_verified",
            "camera_alignment_verified",
        )
    )
    return (
        base
        + geometry
        + ("start_survey_verified", "independent_stop_tested", "action_path_verified")
        + ACTION_CHECKS[action]
    )


clock = time.monotonic_ns


def encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(plan):
    return hashlib.sha256(encoded(plan).encode()).hexdigest()


def require(condition, why):
    if not condition:
        raise ValueError(why)


def limits(q, profile):
    require(set(q) == set(JOINTS), "Need all six joints")
    for joint, v in q.items():
        lo, hi = profile["validated_ranges_raw"][joint]
        require(
            type(v) in (int, float) and math.isfinite(v) and lo <= v <= hi,
            f"{joint} {v} outside [{lo}, {hi}]",
        )
        if joint in AXES:
            require(
                min(v - lo, hi - v) >= 30, f"{joint} lacks 30 count planning margin"
            )


def validate(plan, profiles):
    """Validate all segments before authorization, including start and end ramps.

    Segments are exact arm_server traj payloads at ordinary streaming rates.
    A descent is always contact monitored and never mixed with jaw closure.
    """
    action = plan.get("commission")
    require(action is None or action in ACTION_CHECKS, "Unknown commissioning action")
    stages = (action,) if action else STAGES
    require(
        plan["arm"] in ARMS and set(plan["stages"]) == set(stages), "Missing stages"
    )
    for k in ("calibration", "observation", "decision", "run_id", "target"):
        require(isinstance(plan[k], str) and plan[k], f"Missing {k}")
    for side in ARMS:
        profile = profiles[side]
        # arm_server advertises grasp=None when the gripper is disabled.
        # Only a noncontact commissioning path may use that server mode.
        passive = (
            action in ("joint", "park", "cartesian", "approach")
            and profile.get("grasp", {}).get("approved") is False
        )
        if passive:
            require(
                profile["streaming"]["max_speed_raw_per_s"] <= 20,
                "Passive jaw commissioning needs a bounded stream",
            )
        require(
            profile["approved"] is True
            and profile["joint_tests_passed"] is True
            and all(
                profile[k]["approved"] is True
                for k in (
                    ("streaming", "multi_joint")
                    if passive
                    else ("grasp", "streaming", "multi_joint")
                )
            ),
            f"{side} profile not approved",
        )
        limits(plan["park"][side], profile)

    profile = profiles[plan["arm"]]
    stream, grasp = profile["streaming"], profile["grasp"]
    if action in (None, "closure"):
        require(0 < grasp["gripper_speed_raw"] <= 50, "Gripper profile exceeds 50")
    cap = min(
        20,
        stream["max_speed_raw_per_s"],
        grasp["descend_speed_raw_per_s"] if grasp["approved"] else 20,
        profile["multi_joint"]["max_speed_raw_per_s"],
    )
    last = plan["park"][plan["arm"]]
    origin = last
    if action == "joint":
        require(len(plan["stages"][action]) == 1, "One joint test segment only")
        require(plan["joint"] in AXES, "Select one arm joint")
    for stage in stages:
        segments = plan["stages"][stage]
        require(isinstance(segments, list) and segments, f"Empty {stage}")
        for seg in segments:
            require(
                set(seg) == {"dt", "points", "descent"}
                and type(seg["descent"]) is bool,
                "Unsupported segment",
            )
            dt, pts = seg["dt"], seg["points"]
            require(dt in [1 / hz for hz in stream["rates_hz"]], "Unapproved tick")
            require(
                2 <= len(pts) <= stream["max_points"]
                and (len(pts) - 1) * dt <= stream["max_duration_s"],
                "Invalid trajectory length",
            )
            require(pts[0] == last, "Discontinuous path")
            if action:
                require(seg["descent"] == (action == "descent"), "Wrong contact mode")
            if seg["descent"]:
                require((len(pts) - 2) * dt >= 1.5, "Contact segment too short")
                require(
                    all(p["gripper"] == pts[0]["gripper"] for p in pts),
                    "Jaw motion during descent",
                )
            for p in pts:
                limits(p, profile)
                if action and action != "closure":
                    require(
                        p["gripper"] == origin["gripper"],
                        "No gripper motion authorized",
                    )
                if action == "joint":
                    j = plan["joint"]
                    require(
                        all(p[k] == origin[k] for k in AXES if k != j),
                        "Multiple joints in single joint test",
                    )
                    require(
                        abs(p[j] - origin[j])
                        <= min(
                            12,
                            profile["max_step_raw"],
                            profile["max_session_displacement_raw"],
                        ),
                        "Joint test displacement",
                    )
                if action == "closure":
                    require(
                        all(p[k] == origin[k] for k in AXES), "Arm moved during closure"
                    )
            if action == "joint":
                j = plan["joint"]
                step = pts[-1][j] - origin[j]
                require(
                    step != 0
                    and all((b[j] - a[j]) * step >= 0 for a, b in zip(pts, pts[1:])),
                    "One directional joint test only",
                )
            if action == "closure":
                direction = profile["gripper_open_direction"]
                require(
                    direction in (-1, 1)
                    and all(
                        direction * (b["gripper"] - a["gripper"]) <= 0
                        for a, b in zip(pts, pts[1:])
                    ),
                    "Wrong closure direction",
                )
            for j in JOINTS:
                v0 = 0
                for a, b in zip(pts, [*pts[1:], pts[-1]]):
                    v = (b[j] - a[j]) / dt
                    require(abs(v) <= cap + 1e-7, f"{j} speed")
                    require(
                        abs(v - v0) / dt <= stream["max_accel_raw_per_s2"] + 1e-6,
                        f"{j} acceleration",
                    )
                    v0 = v
            last = pts[-1]
        if stage in ("grab", "place"):
            require(
                any(seg["descent"] for seg in segments), "Missing monitored descent"
            )
    if not action:
        require(last == origin, "Must end parked")
    elif action == "park":
        require(last == plan["park_endpoint"], "Wrong park endpoint")
    elif action == "closure":
        require(last["gripper"] != origin["gripper"], "Empty closure")


class SO101Adapter:
    """Exclusive, already supervised ArmClient transports, never created here.

    The provider must separately provide independent emergency stop, live
    feedback and watchdog. No client in the normal camera dashboard.
    """

    mode = "supervised"

    def __init__(self, clients, profiles, verify):
        require(callable(verify), "Need independent camera and feedback verifier")
        self.verify = verify
        require(
            set(clients) == set(ARMS) and clients["left"] is not clients["right"],
            "Need two independent transports",
        )
        self.clients = dict(clients)
        self.profiles = json.loads(encoded(profiles))
        self.dispatch = {side: threading.Lock() for side in ARMS}
        for side in ARMS:
            self.check_server(side)

    def check_server(self, arm):
        profile = self.profiles[arm]
        hello = self.clients[arm].hello
        expected_grasp = profile["grasp"]
        if expected_grasp.get("approved") is False:
            expected_grasp = None
        require(
            hello.get("ready") is True
            and hello.get("ok") is True
            and hello.get("ranges") == profile["validated_ranges_raw"]
            and "grasp" in hello
            and hello["grasp"] == expected_grasp
            and hello.get("streaming") == profile["streaming"],
            f"{arm} server settings differ from reviewed profile",
        )

    def execute(self, arm, segment, cancelled, *, send_jaw=True):
        c = self.clients[arm]
        if self.profiles[arm]["grasp"].get("approved") is not True:
            require(not send_jaw and not segment["descent"], "Gripper disabled")
        msg = dict(
            cmd="traj",
            dt=segment["dt"],
            points=[
                dict(
                    q={j: p[j] for j in AXES},
                    **({"g": p["gripper"]} if send_jaw else {}),
                )
                for p in segment["points"]
            ],
        )
        if segment["descent"]:
            msg.update(
                slow_from=1,
                contact=dict(
                    joints=["shoulder_lift", "elbow_flex", "wrist_flex"],
                    delta=self.profiles[arm]["grasp"]["contact_lag_delta_raw"],
                ),
            )
        # Serialize submission with stop but never wait for a reply under this lock.
        with self.dispatch[arm]:
            self.check_server(arm)
            require(not cancelled.is_set(), "Cancelled")
            c.n += 1
            mid = c.n
            c._send(dict(msg, id=mid))
        reply = c._reply(mid)
        require(
            reply.get("ok") is True
            and not reply.get("contact")
            and not reply.get("stop"),
            reply.get("reason")
            or reply.get("error")
            or "Motor controller rejected trajectory",
        )
        return reply

    def stop(self, arm):
        with self.dispatch[arm]:
            self.clients[arm].stop()


class Supervisor:
    def __init__(
        self,
        log_path,
        controller=None,
        *,
        park_reference=None,
        commissioning_reference=None,
    ):
        # Supplied by the trusted local integration after a physical survey.
        # Never derive a default from a plan, a browser or the current readings.
        self._commission = None
        self._commission_limits = {}
        if commissioning_reference is not None:
            ref = json.loads(encoded(commissioning_reference))
            require(
                controller is not None
                and ref.get("verified") is True
                and ref["profiles_digest"] == digest(controller.profiles)
                and set(ref["positions"]) == set(ARMS),
                "Invalid commissioning survey",
            )
            for side in ARMS:
                profile = controller.profiles[side]
                ranges = ref["reviewed_ranges"][side]
                for j in JOINTS:
                    lo, hi = profile["validated_ranges_raw"][j]
                    a, b = ranges[j]
                    require(
                        type(a) is int and type(b) is int and lo <= a < b <= hi,
                        "Commissioning cannot expand limits",
                    )
                self._commission_limits[side] = dict(
                    profile, validated_ranges_raw=ranges
                )
                limits(ref["positions"][side], self._commission_limits[side])
            self._commission = ref
        self._park = None
        if park_reference is not None:
            ref = json.loads(encoded(park_reference))
            require(
                controller is not None
                and ref.get("verified") is True
                and isinstance(ref.get("calibration"), str)
                and ref["calibration"]
                and set(ref["positions"]) == set(ARMS)
                and ref["profiles_digest"] == digest(controller.profiles),
                "Invalid parking survey",
            )
            for side in ARMS:
                limits(ref["positions"][side], controller.profiles[side])
            self._park = ref
        self.path = Path(log_path)
        self.controller = controller
        self.lock = threading.RLock()
        self.state = "locked"
        self.last_event = self.verification = self.plan = self.token = self.fault = None
        self.joints = {}
        self._feedback = {side: deque(maxlen=192) for side in ARMS}
        self.used = set()
        self.cancelled = threading.Event()
        self.busy = False
        self.lease = self.deadline = 0
        self.closed = False
        self.stage_deadline = float("inf")
        self.worker = None

    def _event(self, name, **data):
        event = dict(
            event=name, time_ns=time.time_ns(), stamp_ns=clock(), mode=self.mode, **data
        )
        if self.plan:
            event.update(
                run_id=self.plan["run_id"], arm=self.plan["arm"], digest=self.key
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(encoded(event) + "\n")
        # The full plan and trajectory stay in the audit log.
        self.last_event = {
            k: v
            for k, v in event.items()
            if k not in ("segment", "plan", "approval", "feedback")
        }

    @property
    def mode(self):
        return self.controller.mode if self.controller else "monitor"

    def observe(self, arm, joint_positions_dict, blocks_list, monotonic_ns):
        """Read only telemetry. Cannot refresh a motion lease."""
        require(
            arm in ARMS and type(monotonic_ns) is int and monotonic_ns <= clock(),
            "Invalid sample",
        )
        with self.lock:
            if self.joints.get(arm, {}).get("stamp_ns", -1) < monotonic_ns:
                self.joints[arm] = dict(
                    positions=dict(joint_positions_dict),
                    blocks=list(blocks_list),
                    stamp_ns=monotonic_ns,
                )
                self._feedback[arm].append(self.joints[arm])

    def feedback_at(self, stamp_ns):
        """Copy actual replies at or before camera arrival without touching the lease."""
        with self.lock:
            out = {}
            for side, rows in self._feedback.items():
                for row in reversed(rows):
                    if row["stamp_ns"] <= stamp_ns:
                        out[side] = deepcopy(row)
                        break
            return out

    def turn_start(self):
        """Read only planning precondition. No automatic recovery or motion."""
        with self.lock:
            return self._parking_check()

    def _parking_check(self, reserving=False):
        blocks = []
        if (
            self.closed
            or self.fault
            or self.busy
            or (self.plan is not None and not reserving)
        ):
            blocks.append("Supervisor unavailable or workspace reserved")
        if not self._park:
            blocks.append("No surveyed parking reference for both arms")
        elif digest(self.controller.profiles) != self._park["profiles_digest"]:
            blocks.append("Parking survey profile mismatch")
        for side in ARMS:
            row = self.joints.get(side)
            if not row or clock() - row["stamp_ns"] >= 100_000_000:
                blocks.append(f"{side} needs fresh feedback")
                continue
            blocks.extend(f"{side} {b}" for b in row["blocks"])
            if self._park:
                q = row["positions"]
                try:
                    limits(q, self.controller.profiles[side])
                except (ValueError, TypeError, KeyError) as exc:
                    blocks.append(f"{side} {exc}")
                    continue
                for joint, target in self._park["positions"][side].items():
                    if abs(q[joint] - target) > 3:
                        blocks.append(f"{side} {joint} outside parking tolerance")
        return dict(
            ready=not blocks,
            blocks=blocks,
            calibration=self._park["calibration"] if self._park else None,
        )

    def _blocks(self):
        if self.fault:
            return [self.fault, "Local recovery required"]
        if self.closed:
            return ["Supervisor closed"]
        if not self.controller:
            return [
                "No supervised motor transport or independent stop channel",
                "Verified arm and wrist calibration, parking and collision checks missing",
                "No local run authorization",
            ]
        if self.plan is None:
            return ["No local run authorization"]
        if clock() >= min(self.lease, self.deadline, self.stage_deadline):
            return ["Interlock heartbeat or authorization expired"]
        if self.busy:
            return ["Waiting for motion and camera verification"]
        return []

    def status(self):
        with self.lock:
            blocks = self._blocks()
            allowed = [] if blocks else [self.stages[self.index]]
            arms = {
                a: dict(row, age_ms=round((clock() - row["stamp_ns"]) / 1e6))
                for a, row in self.joints.items()
            }
            return json.loads(
                encoded(
                    dict(
                        mode=self.mode,
                        turn_start=self.turn_start(),
                        state=self.state,
                        blocks=blocks,
                        allowed=allowed,
                        motion_allowed=bool(allowed) and self.mode == "supervised",
                        joints=arms,
                        plan_id=self.token,
                        last_event=self.last_event,
                        verification=self.verification,
                        reservation=dict(
                            owner=self.plan["arm"], workspace="whole table"
                        )
                        if self.plan
                        else None,
                    )
                )
            )

    def _check(self, evidence, expected=None):
        now = clock()
        require(evidence["digest"] == self.key, "Evidence for a different plan")
        checks = required_checks(self.plan.get("commission"))
        if self.controller.profiles[self.plan["arm"]]["grasp"].get("approved") is False:
            checks += ("gripper_torque_off",)
        require(
            all(evidence.get(k) is True for k in checks),
            "Interlock missing or unsafe: "
            + ", ".join(k for k in checks if evidence.get(k) is not True),
        )
        stamp = evidence["stamp_ns"]
        require(
            type(stamp) is int and 0 <= now - stamp < self.timeout, "Stale feedback"
        )
        require(
            type(evidence["camera_ns"]) is int
            and 0 <= now - evidence["camera_ns"] < 500_000_000,
            "Stale camera",
        )
        for side in ARMS:
            pos = evidence["positions"][side]
            limits(pos, self.controller.profiles[side])
            if self.plan.get("commission"):
                limits(pos, self._commission_limits[side])
            target = self.plan["park"][side] if side != self.plan["arm"] else expected
            if target is not None:
                require(
                    all(abs(pos[k] - target[k]) <= 3 for k in JOINTS),
                    f"{side} pose mismatch",
                )
        return stamp

    def authorize(self, plan, approval, evidence):
        """Local operator only. No HTTP handler may call this method."""
        with self.lock:
            require(
                self.controller is not None
                and not self.closed
                and not self.fault
                and self.plan is None
                and not self.busy,
                "Workspace unavailable",
            )
            plan = json.loads(encoded(plan))
            validate(plan, self.controller.profiles)
            action = plan.get("commission")
            self.stages = (action,) if action else STAGES
            ref = self._commission if action else self._park
            if action:
                require(
                    approval.get("action") == action,
                    "Specific local action approval required",
                )
            if action == "park":
                require(
                    self._park
                    and self._park["calibration"] == plan["calibration"]
                    and self._park["profiles_digest"]
                    == digest(self.controller.profiles)
                    and self._park["positions"][plan["arm"]] == plan["park_endpoint"],
                    "No surveyed park endpoint",
                )
            require(
                ref is not None
                and plan["calibration"] == ref["calibration"]
                and plan["park"] == ref["positions"]
                and digest(self.controller.profiles) == ref["profiles_digest"],
                "Missing or mismatched parking survey",
            )
            if action:
                validate(plan, self._commission_limits)
            self.key = digest(plan)
            self.profile_key = digest(self.controller.profiles)
            require(
                approval["digest"] == self.key
                and approval["go"] is True
                and plan["run_id"] not in self.used,
                "Missing or replayed approval",
            )
            self.deadline = approval["expires_ns"]
            require(
                type(self.deadline) is int
                and 0 < self.deadline - clock() <= 120_000_000_000,
                "Invalid approval expiry",
            )
            self.timeout = (
                min(
                    100,
                    *(
                        p["streaming"]["watchdog_ms"]
                        for p in self.controller.profiles.values()
                    ),
                )
                * 1_000_000
            )
            self.plan = plan
            try:
                stamp = self._check(evidence, plan["park"][plan["arm"]])
                for side in ARMS:
                    self.observe(side, evidence["positions"][side], [], stamp)
                for side in ARMS:
                    row = self.joints[side]
                    require(
                        row["stamp_ns"] == stamp
                        and not row["blocks"]
                        and row["positions"] == evidence["positions"][side],
                        "Conflicting parking feedback",
                    )
                # _check matches both arms against the independent start survey.
                parking = (
                    dict(ready=True, blocks=[], commission=action)
                    if action
                    else self._parking_check(reserving=True)
                )
                require(parking["ready"], ", ".join(parking["blocks"]))
                self._event(
                    "reserved",
                    plan=plan,
                    approval=approval,
                    feedback=evidence,
                    turn_start=parking,
                )
            except Exception:
                self.plan = None
                raise
            self.used.add(plan["run_id"])
            self.lease = stamp + self.timeout
            self.expected = plan["park"][plan["arm"]]
            self.stage_deadline = float("inf")
            self.index = 0
            self.token = secrets.token_urlsafe(16)
            self.verification = None
            self.state = "ready"
            self.cancelled = threading.Event()
            threading.Thread(
                target=self._watch, args=(self.cancelled,), daemon=True
            ).start()
            return self.status()

    def heartbeat(self, evidence):
        """Independent, trusted producer only. Never accept an HTTP heartbeat."""
        with self.lock:
            require(self.plan and not self.fault, "No active reservation")
            try:
                require(
                    clock() < min(self.lease, self.deadline, self.stage_deadline),
                    "Expired lease",
                )
                stamp = self._check(evidence, None if self.busy else self.expected)
                require(stamp + self.timeout > self.lease, "Replayed feedback")
                for side in ARMS:
                    self.observe(side, evidence["positions"][side], [], stamp)
                self.lease = stamp + self.timeout
            except Exception as exc:
                self._halt(f"Interlock failure: {exc}")
                raise

    def _watch(self, cancel):
        while not cancel.wait(0.01):
            with self.lock:
                if cancel is not self.cancelled or not self.plan:
                    return
                if clock() >= min(self.lease, self.deadline, self.stage_deadline):
                    self._halt("Watchdog timeout")
                    return

    def _halt(self, why):
        self.cancelled.set()
        self.stop_ns = clock()
        self.token = None
        self.fault = why
        self.state = "stopped"
        if self.controller and self.plan:
            # A blocked serial writer must never block the browser or the other stop.
            for side in ARMS:
                threading.Thread(
                    target=self.controller.stop, args=(side,), daemon=True
                ).start()
        self._event("stop_requested", reason=why, confirmed=False)

    def command(self, body, *, local=False):
        with self.lock:
            require(type(body) is dict, "Invalid request")
            if body == {"action": "stop"}:
                self._halt("Operator stop requested")
                return self.status()
            require(
                set(body) == {"action", "plan_id"} and type(body["plan_id"]) is str,
                "Expected action and plan_id",
            )
            require(
                not self._blocks()
                and (not self.plan.get("commission") or local is True)
                and self.token == body["plan_id"]
                and body["action"] == self.stages[self.index],
                "Unauthorized, stale or out of order",
            )
            stage = body["action"]
            self._event("requested", action=stage, plan_id=self.token)
            self.token = None
            self.busy = True
            self.state = stage
            self.worker = threading.Thread(
                target=self._execute, args=(stage,), daemon=True
            )
            self.worker.start()
            return self.status()

    def _execute(self, stage):
        arm = self.plan["arm"]
        try:
            for segment in self.plan["stages"][stage]:
                with self.lock:
                    require(
                        digest(self.plan) == self.key
                        and digest(self.controller.profiles) == self.profile_key,
                        "Plan or motion profile changed",
                    )
                    require(
                        not self.fault
                        and clock()
                        < min(self.lease, self.deadline, self.stage_deadline),
                        "Expired lease",
                    )
                    self.stage_deadline = clock() + int(
                        1e9 * (2 + segment["dt"] * len(segment["points"]))
                    )
                    self._event("dispatch", action=stage, segment=segment)
                    require(
                        clock() < min(self.lease, self.deadline, self.stage_deadline),
                        "Interlock expired before submission",
                    )
                if self.plan.get("commission") and stage != "closure":
                    reply = self.controller.execute(
                        arm, segment, self.cancelled, send_jaw=False
                    )
                else:
                    reply = self.controller.execute(arm, segment, self.cancelled)
                end = clock()
                with self.lock:
                    require(
                        not self.fault
                        and end < min(self.lease, self.deadline, self.stage_deadline),
                        "Stopped during motion",
                    )
                    self._event("reply", action=stage, feedback=reply)
                    limits(reply["pos"], self.controller.profiles[arm])
                    if self.plan.get("commission"):
                        limits(reply["pos"], self._commission_limits[arm])
                    target = segment["points"][-1]
                    require(
                        all(abs(reply["pos"][k] - target[k]) <= 3 for k in JOINTS),
                        "Tracking mismatch",
                    )
            evidence = self.controller.verify(self.key, stage, end)
            with self.lock:
                require(
                    not self.fault
                    and clock() < min(self.lease, self.deadline, self.stage_deadline),
                    "Expired verification",
                )
                stamp = self._check(evidence, target)
                require(
                    stamp > end
                    and evidence["camera_ns"] > end
                    and evidence["stage"] == stage
                    and evidence["success"] is True
                    and evidence["observation"],
                    "Postcondition failed",
                )
                if self.plan.get("commission"):
                    require(
                        evidence.get("physical_pose_verified") is True,
                        "Missing independent physical pose verification",
                    )
                self._event("verified", action=stage, evidence=evidence)
                for side in ARMS:
                    self.observe(side, evidence["positions"][side], [], stamp)
                self.expected = target
                self.stage_deadline = float("inf")
                self.verification = json.loads(encoded(evidence))
                self.index += 1
                if self.index == len(self.stages):
                    self.cancelled.set()
                    self.plan = None
                    self.state = "complete"
                else:
                    self.state = "ready"
                    self.token = secrets.token_urlsafe(16)
        except Exception as exc:
            with self.lock:
                if not self.fault:
                    self._halt(str(exc))
        finally:
            with self.lock:
                self.busy = False

    def recover(self, evidence):
        """Local reconciliation only. Does not enable, release or retry."""
        with self.lock:
            require(
                not self.closed and self.fault and self.plan and not self.busy,
                "Cannot recover while a command is pending",
            )
            require(
                evidence["reconciled"] is True and evidence["stop_confirmed"] is True,
                "Physical stop not confirmed",
            )
            stamp = self._check(evidence, self.plan["park"][self.plan["arm"]])
            require(
                stamp > self.stop_ns and evidence["camera_ns"] > self.stop_ns,
                "Need post stop evidence",
            )
            self._event("recovered", evidence=evidence)
            self.plan = self.fault = None
            self.state = "locked"

    def close(self):
        with self.lock:
            self.closed = True
            if self.plan and not self.fault:
                self._halt("Supervisor shutdown")
