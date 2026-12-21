"""Offline audit of one connected wall turn using reviewed public observations.

This adapter does not authorize or dispatch motion. The caller must supply
independent station observations (buffer track, changed stack, upright face)
alongside ordinary advisor scans. No draw identity exists before the flip.
"""

from collections import Counter
from copy import deepcopy

from scripts.connected_wall import stacks
from scripts.flower_row import flowers
from scripts.table_advisor import active, draw_hint, evaluate, stable
from xlerobot_mahjong.claim_review import bind
from xlerobot_mahjong.commissioning import Coordinator, replay
from xlerobot_mahjong.engine_player import ENGINE_FACES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class CollaborativeTurn:
    def __init__(self, records, session, calibration, layout="slide"):
        require(records and session and calibration, "Missing reviewed hand or session")
        self.records = deepcopy(records)
        self.state = replay(self.records)
        require(self.state["current_seat"] == 0, "Await HuBot's turn")
        require(
            all(r.get("layout", layout) == layout for r in records), "Layout changed"
        )
        self.layout = layout
        self.session = session
        self.calibration = calibration
        self.last = int(records[-1]["observation"])
        self.used = set()
        self.log = []
        self.complete = False
        self._start_draw()

    def _start_draw(self):
        self.source = draw_hint(self.records, self.state["phase"])
        require(self.source, "No reviewed drawable wall target")
        x = next(x for k, x, *_ in stacks() if k == self.source.split()[0])
        # The coordinator uses right/left as donor/receiver for the W01 end.
        # Mirror roles at the other end. This is not a reachability claim.
        self.arms = (
            {"right": "right", "left": "left"}
            if x >= 275
            else {"right": "left", "left": "right"}
        )
        self.coord = Coordinator()
        self.track = self.face = self.discard_slot = None

    def task(self):
        if self.complete or self.coord.fault:
            return None
        task = self.coord.view()["plan"][self.coord.step]
        task["arm"] = self.arms[task["arm"]]
        if self.coord.step == 0:
            task["source"] = self.source
        elif self.coord.step == 2:
            task["tile"] = self.face
            if self.face in ENGINE_FACES[34:]:
                task["task"] = "expose flower"
                task["destination"] = f"FL{len(self.state['robot_flowers']) + 1}"
        elif self.coord.step == 3:
            task["tile"] = self.state["decision"]["tile"]
            task["source"] = self.discard_slot
        return task

    def view(self):
        owner = self.coord.owner
        return dict(
            mode="offline",
            motion_allowed=False,
            session=self.session,
            calibration=self.calibration,
            task=self.task(),
            owner=self.arms.get(owner),
            reserved="entire table" if owner else None,
            fault=self.coord.fault,
            state=deepcopy(self.state),
            complete=self.complete,
            log=deepcopy(self.log),
        )

    def begin(self, stamp, command, arm, checks):
        task = self.task()
        require(
            task and arm == task["arm"] and command not in self.used,
            "Wrong arm, task or reused command",
        )
        require(type(stamp) is int and stamp > self.last, "Out of order request")
        require(checks.get("human_access_closed") is True, "Human access is open")
        self.coord.begin(
            stamp, self.arms[arm], checks, command, self.state.get("decision")
        )
        self.used.add(command)
        self.last = stamp
        self.log.append(
            dict(
                command=command,
                task=task,
                start=stamp,
                checks=deepcopy(checks),
                sequence=self.state["sequence"],
            )
        )

    def observations(self, scans, stamp):
        require(len(scans) == 3, "Need three independent observations")
        last = self.last
        for row in scans:
            key = int(row["bundle"])
            require(
                row["session"] == self.session
                and row["calibration"] == self.calibration,
                "Observation belongs to another setup",
            )
            require(
                last < key <= stamp and stamp - key <= 2_000_000_000,
                "Stale or duplicate evidence",
            )
            last = key
        return stable(scans, self.layout)

    def verify(self, scans, stamp):
        hand, items = self.observations(scans, stamp)
        step = self.coord.step
        if step in (0, 1, 4):
            require(
                Counter(hand) == Counter(self.state["robot_hand"]),
                "Unexpected rack change",
            )
            old = active(self.records, self.state)
            require(
                {k: b["tile"] for k, b in items.items()}
                == {k: b["tile"] for k, b in old.items()},
                "Discard history changed",
            )
            require(
                flowers(scans[-1], self.layout) == list(self.state["robot_flowers"]),
                "Flower history changed",
            )
        if step == 0:
            track = scans[0]["buffer"]
            require(
                isinstance(track, str)
                and track
                and all(
                    row["buffer"] == track
                    and row["wall_removed"] == self.source
                    and row["upright"] is None
                    for row in scans
                ),
                "Wrong stack or transfer buffer",
            )
            return dict(track=track)
        require(
            all(row["buffer"] is None for row in scans), "Transfer buffer not cleared"
        )
        if step == 1:
            tile = scans[0]["upright"]["tile"]
            require(
                tile in ENGINE_FACES
                and all(
                    row["upright"]["track"] == self.track
                    and row["upright"]["tile"] == tile
                    and 0.4 <= row["upright"]["confidence"] <= 1
                    for row in scans
                ),
                "Inconsistent transfer or recognition",
            )
            return dict(face=tile)
        require(
            all(row["upright"] is None for row in scans), "Flip station not cleared"
        )
        if step == 4:
            require(
                scans[-1]["rack"] == hand + [None] * (17 - len(hand)),
                "Unfilled rack gap",
            )
            return dict(complete=True)
        view = evaluate(self.records, self.state, scans, layout=self.layout)
        if step == 2:
            action = (
                "Confirm flower" if self.face in ENGINE_FACES[34:] else "Confirm draw"
            )
        else:
            action = "Confirm discard"
        rec = view["options"].get(action)
        expected = self.face if step == 2 else self.state["decision"]["tile"]
        require(
            rec and rec["event"]["tile_type"] == expected,
            "Unexpected tile for " + action,
        )
        rec.update(confirmed_by="offline evidence only", source="offline")
        records = [*self.records, rec]
        state = replay(records)
        changes = dict(records=records, state=state)
        if action == "Confirm flower":
            require(draw_hint(records, state["phase"]), "No replacement available")
        elif step == 2:
            choice = state["decision"]
            require(
                choice and choice["action"] == "DISCARD",
                "Wait for review of non-discard action",
            )
            slot = max(
                i for i, t in enumerate(scans[-1]["rack"], 1) if t == choice["tile"]
            )
            changes.update(
                discard_slot=f"H{slot:02}", before_discard=scans[-1]["rack"].copy()
            )
        else:
            rack = self.before_discard.copy()
            rack[int(self.discard_slot[1:]) - 1] = None
            require(scans[-1]["rack"] == rack, "Different physical discard slot")
        return changes

    def finish(self, stamp, command, feedback, scans):
        require(
            not self.coord.fault
            and self.coord.owner
            and self.coord.command == command
            and type(stamp) is int
            and stamp > self.last,
            "Wrong completion or unresolved fault",
        )
        record = self.log[-1]
        record.update(end=stamp, feedback=deepcopy(feedback))
        try:
            record["evidence_frames"] = [row["bundle"] for row in scans]
            changes = self.verify(scans, stamp)
            evidence = {k: feedback.get(k) for k in ("fresh", "parked", "feedback_ok")}
            require(
                all(x is True for x in evidence.values()),
                "Missing feedback or parking evidence",
            )
            require(feedback.get("human_access_closed") is True, "Workspace reopened")
            evidence[record["task"]["requires"]] = True
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            self.coord.finish(stamp, command, {})
            record.update(success=False, reason=str(exc))
            raise ValueError(f"Task failed, reservation held. {exc}") from exc
        require(self.coord.finish(stamp, command, evidence), "Task verification failed")
        record["success"] = True
        self.last = stamp
        if "track" in changes:
            self.track = record["buffer_track"] = changes["track"]
        if "face" in changes:
            self.face = record["recognized"] = changes["face"]
            record["buffer_track"] = self.track
        if "discard_slot" in changes:
            self.discard_slot = changes["discard_slot"]
            self.before_discard = changes["before_discard"]
        self.complete = changes.get("complete", False)
        if "records" in changes:
            self.state = changes["state"]
            self.records = deepcopy(changes["records"])
            record.update(
                event=self.records[-1]["event"], decision=self.state.get("decision")
            )
            if self.state["phase"] == "awaiting_replacement_draw":
                self._start_draw()
        return self.view()

    def review_response(self, stamp, scans, confirmation):
        """Resolve passes or an opponent meld only after an explicit human review."""
        require(
            self.complete and self.state["phase"] == "awaiting_response",
            "No pending claim window",
        )
        require(confirmation.get("reviewed") is True, "Require explicit claim review")
        self.observations(scans, stamp)
        view = evaluate(
            self.records, self.state, scans, claim=confirmation, layout=self.layout
        )
        action = confirmation["action"]
        require(
            action
            in ("All players passed", "Confirm opponent meld", "Confirm opponent Hu")
            and action in view["options"],
            "Invalid claim review",
        )
        records = [*self.records, view["options"][action]]
        bind(self.state, self.records[-1]["drawable"], confirmation, records[-1])
        records[-1].update(confirmed_by="offline claim review", source="offline")
        self.state = replay(records)
        self.records = deepcopy(records)
        self.last = stamp
        self.log.append(
            dict(
                end=stamp,
                event=records[-1]["event"],
                evidence_frames=[row["bundle"] for row in scans],
            )
        )
        return self.view()
