"""Keep an arm at its default position with the motors on between runs (user, 2026-12-16: "the torque should be on and
put into that default position"; the left arm sinks from there with torque off).

A run that ends at the default position gives its motor server connection to this arm's Hold instead of switching
torque off. The next run on that arm takes the same connection over, so torque never drops in between. The hold ends
with a move to the folded rest pose, where the arm stays by itself, and only then torque goes off.

Not fail safe: without power, USB or this program the motor server lets go and the arm sinks."""

import json
import threading
import time

from scripts import default_pose
from scripts import grasp_tile as gt

ARM = gt.ARM
# Where each arm lay still with torque off (left 2026-12-16 21:32 to 21:38, right 22:40 to 22:43), same calibration.
FOLDED = {
    "left": dict(shoulder_pan=1306, shoulder_lift=1040, elbow_flex=2830, wrist_flex=2374, wrist_roll=2976),
    "right": dict(shoulder_pan=2019, shoulder_lift=888, elbow_flex=3139, wrist_flex=2049, wrist_roll=2131),
}
FOLDED_LIFT_ELBOW_OFFSET = {"left": (380, 366), "right": (-405, -599)}   # homing offsets those numbers belong to
AWAY_S = gt.HOLD_LIMIT_S  # folds this long after the website page was last open. While it is open there is no time
                          # limit, only HOT_C (operator 2026-12-16: "remove the 2 minute limit while the page is open")
HOT_C = 50                # fold here already, so the way home stays under the 55 C limit
NEAR_RAW = 60             # this close to the default position counts as being there
POLL_S = 5.0
RETRY_S = 30.0            # after a fold that could not start


def folded(arm):
    key = default_pose.calibration_key(arm)
    if (key["shoulder_lift"][2], key["elbow_flex"][2]) != FOLDED_LIFT_ELBOW_OFFSET[arm]:
        raise ValueError(f"The {arm} arm was calibrated again: its folded position must be measured again")
    return dict(FOLDED[arm])


class Taken:
    """The held connection in the hands of the next run. Torque is already on, so "enable" only reads the joints."""

    def __init__(self, inner, log):
        inner.log = log
        self.inner, self.used = inner, False
        r = inner.call("positions")
        self.hello = dict(inner.hello, ok=r.get("ok"), pos=r.get("pos") or {}, taken_over=True)

    def call(self, cmd, **kw):
        if cmd == "enable":
            self.used = True
            return self.inner.call("positions")
        return self.inner.call(cmd, **kw)

    def __getattr__(self, name):        # stop, close, p, lock
        return getattr(self.inner, name)


class Hold:
    """One arm's held connection, or nothing."""

    def __init__(self, arm):
        self.arm, self.lock = arm, threading.Lock()
        self.client = self.since = self.goal = self.file = None
        self.temps, self.error, self.next_try = {}, None, 0.0

    @property
    def active(self):
        return self.client is not None

    def pid(self):
        c = self.client
        return None if c is None else str(c.p.pid)

    def give(self, client, goal, folder):
        client = getattr(client, "inner", client)
        file = folder / "hold.jsonl"

        def log(ev):
            with open(file, "a") as f:
                f.write(json.dumps(dict(ev, t=round(time.monotonic(), 2))) + "\n")
        with self.lock:
            client.log = log
            self.client, self.goal, self.since = client, dict(goal), time.monotonic()
            self.temps, self.error, self.next_try = {}, None, 0.0

    def take(self, log):
        with self.lock:
            if self.client is None:
                return None
            taken = Taken(self.client, log)
            self.client = None
            return taken

    def positions(self):
        with self.lock:
            if self.client is None:
                raise RuntimeError("not held")
            r = self.client.call("positions")
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or r.get("reason") or "no reply")
        return {j: int(v) for j, v in r["pos"].items()}

    def due(self, page_seen):
        """Why the arm must fold now, or None. Reads the temperatures. page_seen: monotonic time of the last poll."""
        with self.lock:
            if self.client is None:
                return None
            for _ in range(2):           # one false reading does not count (2026-12-16 gripper misreads)
                r = self.client.call("temps")
                if not r.get("ok"):
                    return "the temperatures cannot be read"
                self.temps = r["temps"]
                hot = {j: t for j, t in self.temps.items() if t >= HOT_C}
                if not hot:
                    break
            else:
                return "motor temperature " + ", ".join(f"{j} {t} °C" for j, t in hot.items())
            if time.monotonic() - max(self.since, page_seen) > AWAY_S:
                return f"the website page was closed for {AWAY_S} s"
        return None

    def view(self):
        since = self.since
        if not self.active:
            return None
        return dict(seconds=round(time.monotonic() - since), error=self.error,
                    hottest=max(self.temps.values()) if self.temps else None)


class Holds:
    """Mixin for website runs, before the Grasp class: start from a held arm, and end at the default position held."""

    holder = None             # this arm's Hold, set by WebMotion before the start
    taken = None
    ends_released = False     # this run goes to a pose where the arm stays by itself
    let_go = False            # the operator chose "Release torque"

    @property
    def rest(self):
        try:
            return self.__dict__["rest"]
        except KeyError:
            raise AttributeError("rest") from None

    @rest.setter
    def rest(self, raw):      # back to the held goal itself: the measured pose sags a little more every run
        self.__dict__["rest"] = {j: self.holder.goal[j] for j in ARM} if self.taken is not None else raw

    def motor_client(self):
        taken = None if self.holder is None else self.holder.take(self.log)
        if taken is None:
            return super().motor_client()
        self.taken, self.torque_on = taken, True
        self.log({"took_over": taken.hello["pos"]})
        return taken

    def gate(self, *a, **kw):
        k = super().gate(*a, **kw)
        if k == "r":
            self.let_go = True
        return k

    def release(self):
        default = None if self.holder is None else default_pose.get(self.arm)
        here = self.pos_raw or {}
        there = default is not None and all(abs(here.get(j, 1e9) - default[j]) <= NEAR_RAW for j in ARM)
        if self.let_go or self.ends_released or self.holder is None \
                or not (there or self.taken is not None or getattr(self, "hold_there", False)):
            return super().release()
        self.holder.give(self.client, default if there else here, self.out)
        self.client, self.torque_on, self.extended = None, False, False
        self.say(f"The motors hold the {self.arm} arm here")

    def halted(self, exc):
        if self.taken is not None and not self.taken.used:     # refused before it moved: keep holding, no question
            self.say(f"STOPPED: {exc}")
            self.snapshot("stopped")
            self.stop_requested = False
            here = self.taken.hello["pos"]
            self.pos_raw = {j: int(here[j]) for j in ARM if j in here}
            return self.release()
        return super().halted(exc)
