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
            require(min(v-lo, hi-v) >= 30, f"{joint} lacks 30 count planning margin")


def validate(plan, profiles):
    """Validate all segments before authorization, including start and end ramps.

    Segments are exact arm_server traj payloads at ordinary streaming rates.
    A descent is always contact monitored and never mixed with jaw closure.
    """
    require(
        plan["arm"] in ARMS and set(plan["stages"]) == set(STAGES), "Missing stages"
    )
    for k in ("calibration", "observation", "decision", "run_id", "target"):
        require(isinstance(plan[k], str) and plan[k], f"Missing {k}")
    for side in ARMS:
        profile = profiles[side]
        require(
            profile["approved"] is True
            and profile["joint_tests_passed"] is True
            and all(
                profile[k]["approved"] is True
                for k in ("grasp", "streaming", "multi_joint")
            ),
            f"{side} profile not approved",
        )
        limits(plan["park"][side], profile)

    profile = profiles[plan["arm"]]
    stream, grasp = profile["streaming"], profile["grasp"]
    require(grasp["gripper_speed_raw"] <= 50, "Gripper profile exceeds 50")
    cap = min(
        20,
        stream["max_speed_raw_per_s"],
        grasp["descend_speed_raw_per_s"],
        profile["multi_joint"]["max_speed_raw_per_s"],
    )
    last = plan["park"][plan["arm"]]
    for stage in STAGES:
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
            if seg["descent"]:
                require((len(pts) - 2) * dt >= 1.5, "Contact segment too short")
                require(
                    all(p["gripper"] == pts[0]["gripper"] for p in pts),
                    "Jaw motion during descent",
                )
            for p in pts:
                limits(p, profile)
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
    require(last == plan["park"][plan["arm"]], "Must end parked")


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
        require(
            hello.get("ready") is True
            and hello.get("ok") is True
            and hello.get("ranges") == profile["validated_ranges_raw"]
            and hello.get("grasp") == profile["grasp"]
            and hello.get("streaming") == profile["streaming"],
            f"{arm} server settings differ from reviewed profile",
        )

    def execute(self, arm, segment, cancelled):
        c = self.clients[arm]
        msg = dict(
            cmd="traj",
            dt=segment["dt"],
            points=[
                dict(q={j: p[j] for j in AXES}, g=p["gripper"])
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
    def __init__(self, log_path, controller=None):
        self.path = Path(log_path)
        self.controller = controller
        self.lock = threading.RLock()
        self.state = "locked"
        self.last_event = self.verification = self.plan = self.token = self.fault = None
        self.joints = {}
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
            allowed = [] if blocks else [STAGES[self.index]]
            arms = {
                a: dict(row, age_ms=round((clock() - row["stamp_ns"]) / 1e6))
                for a, row in self.joints.items()
            }
            return json.loads(
                encoded(
                    dict(
                        mode=self.mode,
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
        require(
            all(evidence.get(k) is True for k in CHECKS),
            "Interlock missing or unsafe: "
            + ", ".join(k for k in CHECKS if evidence.get(k) is not True),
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
                self._event("reserved", plan=plan, approval=approval, feedback=evidence)
                for side in ARMS:
                    self.observe(side, evidence["positions"][side], [], stamp)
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

    def command(self, body):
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
                and self.token == body["plan_id"]
                and body["action"] == STAGES[self.index],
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
                self._event("verified", action=stage, evidence=evidence)
                for side in ARMS:
                    self.observe(side, evidence["positions"][side], [], stamp)
                self.expected = target
                self.stage_deadline = float("inf")
                self.verification = json.loads(encoded(evidence))
                self.index += 1
                if self.index == len(STAGES):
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
