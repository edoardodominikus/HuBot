"""Local link from a reviewed turn to the existing supervisor.

No motor client, approval source, watchdog lease renewal or HTTP commands.
Only the trusted operator process can attach this to a provisioned supervisor.
"""

from copy import deepcopy

from scripts.collaborative_turn import CollaborativeTurn, require
from scripts.execution_supervisor import STAGES, clock, digest
from scripts.stack_height import MARKER_MOVED_PX
from xlerobot_mahjong.claim_review import resolve, verify_result, window
from xlerobot_mahjong.commissioning import replay


def workflow(records, game, version):
    """Show planned ownership only. Never infer reachability from a seat."""
    if not records or not game:
        return dict(blocks=["No confirmed physical hand"], motion_allowed=False)
    result = dict(
        motion_allowed=False, blocks=[], version=version, sequence=game["sequence"]
    )
    if game["phase"] == "awaiting_response":
        result.update(
            claim_window=window(game, records[-1]["drawable"]),
            blocks=["Resolve all claims before the next draw"],
        )
    elif game["current_seat"] != 0:
        result["blocks"].append("Waiting for human evidence")
    elif game["phase"] in ("awaiting_draw", "awaiting_replacement_draw"):
        try:
            turn = CollaborativeTurn(
                records, "review", version, records[-1].get("layout", "connected")
            )
            steps = turn.coord.view()["plan"]
            for i, step in enumerate(steps):
                step.update(
                    arm=turn.arms[step["arm"]],
                    after=steps[i - 1]["task"] if i else None,
                )
            result.update(task=turn.task(), steps=steps)
            result["blocks"].append(
                "Awaiting validated paths, both parked arms and local approval"
            )
        except ValueError as e:
            result["blocks"].append(str(e))
    else:
        result.update(
            decision=game.get("decision"), blocks=["Review hand and current phase"]
        )
    return result


class SupervisedTurn:
    """Bind exactly one already approved supervisor plan to each verified task."""

    def __init__(
        self, records, session, survey, version, supervisor, layout="connected"
    ):
        require(bool(version), "Missing calibration version")
        # Legacy history is readable in the viewer. Execution needs explicit
        # declarations for each prior response window.
        for i, prior in enumerate(records[:-1], 1):
            if prior["event"]["event_type"] != "DISCARD_CONFIRMED":
                continue
            # A corrected face keeps the claim window open. The answers follow the correction.
            while i < len(records) and records[i]["event"]["event_type"] == "DISCARD_CORRECTED":
                i += 1
            require(i < len(records), "Claims are still open")
            result = records[i].get("claim_resolution")
            require(result, "Missing reviewed claim history")
            resolved = resolve(
                replay(records[:i]),
                prior["drawable"],
                result["discard"],
                result["responses"],
            )
            verify_result(resolved, records[i]["event"])
            require(resolved == result, "Claim history changed")
        self.turn = CollaborativeTurn(records, session, survey, layout)
        self.version = version
        self.supervisor = supervisor
        self.pending = None

    def intent(self, snapshot):
        t = self.turn
        task = t.task()
        require(
            task and not t.coord.owner and not self.pending,
            "Task unavailable or reserved",
        )
        require(
            snapshot["mode"] == "live"
            and snapshot["session"] == t.session
            and snapshot["version"] == self.version,
            "Wrong snapshot or calibration",
        )
        require(
            digest((snapshot.get("confirmed") or {}).get("state")) == digest(t.state),
            "Confirmed game state differs from reviewed turn",
        )
        require(
            snapshot["stamp_ns"] > t.last
            and 0 <= clock() - snapshot["stamp_ns"] < 500_000_000,
            "Stale observation",
        )
        require(
            set(snapshot["sync"]["paired_arms"]) == {"left", "right"}
            and not snapshot["sync"]["missing_arms"],
            "Need both paired arms",
        )
        for side in ("left", "right"):
            row = snapshot["arms"][side]
            require(
                not row.get("display_only")
                and not row.get("unaligned")
                and not row["blocks"]
                and 0 <= snapshot["stamp_ns"] - row["stamp_ns"] <= 80_000_000
                and 0 <= clock() - row["stamp_ns"] < 100_000_000,
                "Fresh arm feedback required",
            )
        marker = snapshot.get("marker") or {}
        require(
            all(
                marker.get(k) is not None and 0 <= marker[k] <= MARKER_MOVED_PX
                for k in ("rms_px", "survey_rms_px")
            )
            and not snapshot.get("review")
            and not snapshot.get("proposal"),
            "Check marker alignment and unresolved table changes",
        )
        if t.coord.step == 0:
            slot, layer = task["source"].split()
            cell = snapshot["walls"].get(slot, {})
            require(
                cell.get("top_layer") == layer and not cell.get("conflict"),
                "Wrong or uncertain wall layer",
            )
        payload = dict(
            session=t.session,
            survey=t.calibration,
            version=self.version,
            task=task,
            sequence=t.state["sequence"],
            previous=[entry["command"] for entry in t.log],
            state=t.state,
            observation=str(snapshot["stamp_ns"]),
        )
        return dict(
            arm=task["arm"],
            calibration=self.version,
            observation=payload["observation"],
            decision=digest(payload),
            target=task.get("source") or task.get("destination") or task["task"],
        )

    def attach(self, snapshot, checks):
        """Consume an existing ready reservation. Only an independent local operator can grant it."""
        supervisor = self.supervisor
        with supervisor.lock:
            binding = self.intent(snapshot)
            status = supervisor.status()
            plan = supervisor.plan
            require(
                plan
                and not plan.get("commission")
                and status["state"] == "ready"
                and status["allowed"] == [STAGES[0]]
                and not status["blocks"]
                and status["reservation"]["owner"] == binding["arm"],
                "No ready supervised plan",
            )
            require(
                all(plan.get(k) == v for k, v in binding.items())
                and digest(plan) == supervisor.key,
                "Plan differs from task or observation",
            )
            require(
                checks.get("target_verified") is True
                and checks.get("access_stop_ready") is True,
                "Unverified target or stop",
            )
            self.turn.begin(clock(), plan["run_id"], binding["arm"], checks)
            self.pending = dict(
                key=supervisor.key, command=plan["run_id"], binding=binding
            )

    def finish(self, scans, human_access_closed):
        """After place and return to park, require three fresh station observations."""
        p = self.pending
        require(p is not None, "No attached task")
        with self.supervisor.lock:
            status = self.supervisor.status()
            receipt = status["verification"] or {}
            event = status["last_event"] or {}
            require(
                status["state"] == "complete"
                and status["reservation"] is None
                and event.get("event") == "verified"
                and event.get("run_id") == p["command"]
                and event.get("digest") == p["key"]
                and receipt.get("digest") == p["key"]
                and receipt.get("success") is True
                and receipt.get("stage") == STAGES[-1],
                "Missing matching verified placement",
            )
            require(
                status["turn_start"]["ready"]
                and status["turn_start"]["calibration"] == self.version,
                "Both arms must return to surveyed park",
            )
            require(
                len(scans) == 3
                and all(
                    r.get("twin_version") == self.version
                    and int(r["bundle"]) > max(receipt["camera_ns"], event["stamp_ns"])
                    for r in scans
                ),
                "Need three new observations after verification",
            )
            self.turn.finish(
                clock(),
                p["command"],
                dict(
                    fresh=True,
                    parked=True,
                    feedback_ok=True,
                    human_access_closed=human_access_closed,
                ),
                scans,
            )
            self.pending = None
        return self.view()

    def view(self):
        state = self.turn.view()
        return dict(
            state,
            mode="supervisor evidence",
            version=self.version,
            pending=deepcopy(self.pending),
            blocks=self.supervisor.status()["blocks"],
        )
