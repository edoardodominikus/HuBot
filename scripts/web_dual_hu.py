"""Hu reveal with both arms at once from the website (2026-12-17, needs the dashboard's --two-arm-coordinator).

The same plan and wait rule the simulator passed with (scripts/dual_hu_plan.py, jobs 545 to 550: 17 of 17 standing,
462.4 s against 585.8 s one arm after the other):

  1. the right arm parks (skipped when it is parked already)
  2. the left arm pushes its door block (H01 to H06 in the simulator), then its top slot
  3. the right arm pushes the low part of its share while the left pushes only slots GAP_SLOTS above everything the
     right still has to do (LeftGate), then the left finishes the middle
  4. each arm parks when its share is done, then both go back to their rest pan (left first)

With no door (2026-12-17, the right arm's wrist_flex top raised to its calibration end: the right arm reaches its own
end H01 to H06), both arms start together from their rest, one at each end, and there are no park turns at all: parked
at its inner end the right arm would leave the left 14 mm at H07, at its rest pan it leaves 65 mm even sunk.

A right arm its motors hold in the waiting pose (2026-12-17: it sinks there with torque off) has no park turns: its
run takes the held connection over and ends held there again; the operator folds it afterwards.

Each arm runs the website's own run classes (WebHuPush with the gate, WebParkArm) with its own motor server, and every
motion command of both goes through the coordinator (scripts/coordinated_client.py). This object is the website's one
run: its prompt is the open prompt of whichever arm asks (left first), keys go to that arm, STOP and the heartbeat stop
both arms, and a stop or halt on one arm stops the other (it holds where it is).

mode "hu-both-dry": both arms visit above their slots in the same order and timing rule without lowering (no tile is
touched); the combined push is locked until the operator confirms one on this survey. Starting either is the
operator's go for that one run only."""
import json
import threading
import time
from datetime import datetime

from scripts import dual_hu_plan as dhp
from scripts import grasp_tile as gt
from scripts import hu_push

POLL_S = 0.1


class KeyRouter:
    """job.keys of the combined run: a key goes to the arm whose prompt is open."""

    def __init__(self, parent):
        self.parent = parent

    def put(self, k):
        sub = self.parent.prompting()
        if k == "h" and sub is not None and self.parent.all_halted():
            # both arms hold and ask: the stop has been seen. The coordinator lets this arm go home again and still
            # checks its way against where the other arm stands (a stop of one arm used to refuse the other's h).
            self.parent.factory.co.clear_stop()
            sub.stop_requested = False      # a stop that came in while its halt was still being asked
        if sub is not None:
            sub.keys.put(k)
        elif k == "stop":
            self.parent.request_stop()


class Clients:
    """job.client of the combined run: closing it closes every arm's motor client."""

    def __init__(self, clients):
        self.clients = clients

    def close(self):
        for c in self.clients:
            try:
                c.close()
            except Exception:
                pass

    def stop(self):
        for c in self.clients:
            try:
                c.stop()
            except Exception:
                pass


class HeldThere:
    """In place of a park run that is not needed (the motors hold the arm in its waiting pose, or no door): nothing
    to do."""

    def __init__(self, arm):
        self.arm, self.finished, self.completed = arm, True, True


class WebDualHu(threading.Thread):
    def __init__(self, factory, plan, both, dry, right_parked, kind="hu"):
        """factory: object with hu(arm, slots, down, gate, dry) and park(arm, to, other_raw=None) returning unstarted
        website runs, launch(sub, parent) to start one, and co (the coordinator). plan: the website's hu plan. both:
        plan["both"] (orders, door, door_block). kind "claim" (2026-12-19 operator: "for chi pong kang hubot needs to
        discard which tiles to make a group first ... it should be both arm doing task in parallel depending on which
        tiles is closer to who but keep in mind not to let them crash"): orders hold only HuBot's claim tiles, each in
        the share of the arm the hu plan gives it. An arm with nothing to push stays where it is."""
        super().__init__(daemon=True)
        if kind not in ("hu", "claim"):
            raise ValueError(f"Unknown kind {kind}")
        self.factory, self.plan, self.both, self.dry, self.kind = factory, plan, both, bool(dry), kind
        self.right_parked = bool(right_parked)
        self.arm = "both"
        self.mode = self.web_mode = ("hu-both" if kind == "hu" else "claim-both") + ("-dry" if dry else "")
        self.status = "Starting both arms"
        self.events = []
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = gt.runs_dir() / f"{stamp}-{self.mode}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.finished = self.completed = self.stop_requested = False
        self.offset_mm, self.progress, self.unattended = None, None, False
        self.subs = []                      # every arm run started, in order
        self.hu = {}                        # arm -> its hu push run
        self.parked_after = {}              # arm -> its park run after its share
        self.keys = KeyRouter(self)
        self.slots = list(both["orders"]["left"]) + list(both["orders"]["right"])
        self.stop_reason = None
        self.no_parks = False               # set at the start: the plan has no door
        self.right_held = False             # set at the start: the motors hold the right arm in its waiting pose

    # what the website reads -----------------------------------------------------------------------------------------
    def live(self):
        return [s for s in self.subs if not s.finished or s.torque_on]

    def prompting(self):
        for arm in ("left", "right"):
            for s in self.subs:
                if s.arm == arm and getattr(s, "prompt", None):
                    return s
        return None

    @staticmethod
    def halted(s):
        """This arm run stopped, its motors hold, and it asks the operator for r or h (or only r)."""
        return not s.finished and s.torque_on and bool(getattr(s, "prompt", None)) and "r" in tuple(s.prompt_keys or ())

    def all_halted(self):
        live = self.live()
        return bool(live) and all(s.finished or self.halted(s) for s in live)

    @property
    def prompt(self):
        s = self.prompting()
        return None if s is None else f"{s.arm.upper()} ARM: {s.prompt}"

    @property
    def prompt_id(self):
        s = self.prompting()
        return None if s is None else s.prompt_id

    @property
    def prompt_keys(self):
        s = self.prompting()
        return () if s is None else tuple(s.prompt_keys or ())

    @property
    def torque_on(self):
        return any(s.torque_on for s in self.subs)

    @property
    def client(self):
        cs = [s.client for s in self.subs if getattr(s, "client", None) is not None]
        return Clients(cs) if cs else None

    @property
    def temps(self):
        out = {}
        for s in self.subs:
            out.update({f"{s.arm} {k}": v for k, v in (s.temps or {}).items()})
        return out

    @property
    def pushed(self):
        return [k for a in ("left", "right") if a in self.hu for k in self.hu[a].pushed]

    @property
    def skipped(self):
        return {k: v for a in ("left", "right") if a in self.hu for k, v in self.hu[a].skipped.items()}

    @property
    def empty(self):
        return [k for a in ("left", "right") if a in self.hu for k in getattr(self.hu[a], "empty", ())]

    def log(self, ev):
        ev = dict(ev, t=round(time.monotonic(), 2))
        self.events.append(ev)
        try:
            (self.out / "events.json").write_text(json.dumps(self.events, indent=1, default=str) + "\n")
        except OSError:
            pass

    def say(self, s):
        self.status = s
        self.log({"status": s})

    def request_stop(self):
        """STOP, the heartbeat, or the other arm's stop: every arm run stops and holds where it is."""
        self.stop_requested = True
        self._stop_arms()               # the motors first: nothing may delay them (2026-12-17 20:42: a path check did)
        self.factory.co.stop_all("operator", "stop pressed")    # an arm waiting in the coordinator ends too
        self._stop_arms()               # a command that left the coordinator in between

    def _stop_arms(self):
        for s in self.live():
            if self.halted(s):
                continue                # it stands and asks already: a stop now would only refuse its own h later
            try:
                s.request_stop()
            except Exception:
                pass

    # the run ---------------------------------------------------------------------------------------------------------
    def run(self):
        try:
            self.sequence()
        except gt.Halt as exc:
            self.say(f"STOPPED: {exc}")
        except Exception as exc:                 # never leave the other arm running after a failure here
            self.say(f"STOPPED: {type(exc).__name__}: {exc}")
        finally:
            if not self.completed:
                self.request_stop()
                self.wait_all()                  # the arms' own runs hold and ask the operator (r or h)
            for a in ("left", "right"):
                if self.factory.co.state.get(a) == "active":
                    self.factory.co.idle(a)
            self.finished = True

    def start_sub(self, sub):
        self.subs.append(sub)
        self.log({"start": dict(arm=sub.arm, mode=getattr(sub, "mode", None), run=str(sub.out))})
        self.factory.launch(sub, self)
        return sub

    def wait_all(self):
        """Until every started arm run has ended (a halted one waits for the operator's r or h first)."""
        while any(s.ident is not None and not s.finished for s in self.subs):
            time.sleep(POLL_S)

    def settle_idle(self):
        """An arm whose runs have all ended stands still: idle in the coordinator, so the other arm is not held back
        by it (and is refused at once, not after the wait limit, when it truly stands in the way)."""
        co = self.factory.co
        for arm in ("left", "right"):
            mine = [s for s in self.subs if s.arm == arm]
            if mine and all(s.finished for s in mine) and co.state.get(arm) == "active":
                q = getattr(mine[-1], "pos_raw", None)
                if q:
                    co.hold_pose(arm, co.models[arm].q(q))
                co.idle(arm)

    def check(self):
        """Halt when STOP was pressed or an arm run ended without completing (the other one stops too)."""
        if self.stop_requested:
            raise gt.Halt(self.stop_reason or "stop pressed")
        for s in self.subs:
            if s.finished and not s.completed or self.halted(s):
                # halted too (2026-12-17 17:18): the left waited 120 s, stretched out, for a right arm that had stopped
                # and was asking the operator
                self.stop_reason = f"the {s.arm} arm stopped ({s.status})"
                # the other arm stops too, also when it waits for the right arm (LeftGate) or in the coordinator
                self.factory.co.stop_all(s.arm, self.stop_reason)
                raise gt.Halt(self.stop_reason)
        co = self.factory.co
        if co.stopped is not None:
            self.stop_reason = f"the {co.stopped[0]} arm stopped ({co.stopped[1]})"
            raise gt.Halt(self.stop_reason)

    def run_one(self, sub):
        self.start_sub(sub)
        while not sub.finished:
            self.check()
            time.sleep(POLL_S)
        self.settle_idle()
        self.check()

    def sequence(self):
        f, co = self.factory, self.factory.co
        orders, door, block = self.both["orders"], self.both.get("door"), list(self.both.get("door_block") or [])
        helper = list(self.plan.get("helper") or [])
        self.log({"web_start": dict(mode=self.mode, orders=orders, door=door, door_block=block, helper=helper,
                                    right_parked=self.right_parked, plan_time=self.plan.get("time"))})
        self.right_held = getattr(f, "held", lambda a: False)("right")
        self.no_parks = not door                  # one arm at each end from the start: nobody parks
        self.log({"right_held": self.right_held, "no_parks": self.no_parks})
        if not self.right_parked and not self.no_parks:
            self.say("Right arm: turning its base to park")
            self.run_one(f.park("right", "park"))
        together = not door and dhp.same_way(orders)    # both go the same way: the right keeps its distance, not the left
        gate = dhp.RightGate(orders, co, gt.Halt) if together else dhp.LeftGate(orders, co, gt.Halt, door_block=block)
        has = {a: bool(orders[a]) for a in ("left", "right")}
        if not all(has.values()):
            if door or not any(has.values()):
                raise gt.Halt("nothing to push" if not any(has.values()) else "a plan with a door needs both arms")
            for a in ("left", "right"):
                if not has[a]:                    # it stands where it is: nothing for it to do, nothing to wait for
                    self.parked_after[a] = HeldThere(a)
        left = None
        if has["left"]:
            self.say("Left arm: pushing its first block" + (" (dry run: above each slot only)" if self.dry else ""))
            left = self.hu["left"] = f.hu("left", orders["left"], helper, None if together or not has["right"] else gate,
                                          self.dry)
            gate.left = left
            self.start_sub(left)
        while True:
            self.check()
            if has["right"] and "right" not in self.hu and (
                    left is None or dhp.right_may_start(orders, door, block, dhp.done_of(left), left.finished)):
                self.say("Both arms working: the right arm starts its share" if left is not None else
                         "Right arm: pushing its share")
                co.log("right_go", why=f"{door} done" if door else "no door needed")
                right = self.hu["right"] = f.hu("right", orders["right"], helper + block,
                                                gate if together and left is not None else None, self.dry)
                gate.right = right
                if left is not None:
                    left.other_run, right.other_run = right, left
                self.start_sub(right)
            for arm, job in list(self.hu.items()):
                if job.finished and job.completed and arm not in self.parked_after and arm == "right" \
                        and self.right_held:
                    self.say("Right arm: share done, its motors hold it" + ("" if self.no_parks else " in its waiting pose"))
                    self.parked_after[arm] = HeldThere(arm)
                    continue
                if job.finished and job.completed and arm not in self.parked_after and self.no_parks:
                    self.say(f"{arm.capitalize()} arm: share done, back at its rest")
                    self.parked_after[arm] = HeldThere(arm)
                    continue
                if job.finished and job.completed and arm not in self.parked_after:
                    other = self.hu.get("left" if arm == "right" else "right")
                    self.say(f"{arm.capitalize()} arm: share done, parking")
                    self.parked_after[arm] = self.start_sub(
                        f.park(arm, "park", getattr(other, "pos_raw", None) if other is not None else None))
            self.settle_idle()
            if len(self.parked_after) == 2 and all(p.finished for p in self.parked_after.values()):
                break
            time.sleep(POLL_S)
        self.check()
        for arm in ("left", "right"):
            if (arm == "right" and self.right_held) or self.no_parks:
                continue
            self.say(f"{arm.capitalize()} arm: back to its rest pan")
            self.run_one(f.park(arm, "rest"))
        self.completed = True
        n = len(self.pushed)
        if self.kind == "claim":
            self.say(f"Claim tiles {'dry run ' if self.dry else ''}done: {n} of {len(self.slots)} pushed over")
            return
        self.say(f"Hu with both arms {'dry run ' if self.dry else ''}complete: "
                 + (f"visited {len(self.slots)} slots" if self.dry else f"{n} of {len(self.slots)} tiles pushed")
                 + (". The motors still hold the right arm: press Fold and torque off for it" if self.right_held and not self.no_parks
                    else ". Both arms are back where they started" if self.no_parks else ""))


class WebDualDefault(WebDualHu):
    """Both arms to their saved default positions at the same time (2026-12-18 operator: "can both arms to saved
    position to be running together in parallel?"). Needs the dashboard's --two-arm-coordinator.

    Each arm runs its own default move (the website's WebGoDefault: the way is checked against the table and against
    the other arm standing at its default, and the motors hold the arm there). Every motion command of both goes
    through the coordinator, which checks it against the other arm's reserved path and makes an arm wait while the
    other is in the way. Offline (2026-12-18, saved defaults, pose E for the left): from rest or folded, the two whole
    paths stay at least 100 mm apart, so neither waits. As the combined hu: STOP, the heartbeat, or a stop or halt
    on one arm stops the other, which holds where it is and asks r or h.

    mode "fold-both" (2026-12-18 operator: "add both arm return torgue button that also run together"): both arms to
    their folded positions at once, then torque off, as the single arm Fold and torque off."""

    WORDS = {"default-both": ("Both arms are moving to their saved positions",
                              "Both arms are at their saved positions, held by the motors"),
             "fold-both": ("Both arms are folding", "Both arms are folded, torque off")}

    def __init__(self, factory, subs, mode="default-both"):
        threading.Thread.__init__(self, daemon=True)
        self.factory, self.pending = factory, list(subs)
        self.arm = "both"
        if mode not in self.WORDS:
            raise ValueError(f"Unknown mode {mode}")
        self.mode = self.web_mode = mode
        self.status = "Starting both arms"
        self.events = []
        self.out = gt.runs_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-{mode}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.finished = self.completed = self.stop_requested = False
        self.offset_mm, self.progress, self.unattended = None, None, False
        self.subs, self.hu, self.parked_after, self.slots = [], {}, {}, []
        self.keys = KeyRouter(self)
        self.stop_reason = None

    def sequence(self):
        self.log({"web_start": dict(mode=self.mode, goals={s.arm: getattr(s, "default", None) for s in self.pending})})
        self.say(self.WORDS[self.mode][0])
        for sub in self.pending:
            self.start_sub(sub)
        while not all(s.finished for s in self.subs):
            self.check()
            self.settle_idle()
            time.sleep(POLL_S)
        self.settle_idle()
        self.check()
        self.completed = True
        self.say(self.WORDS[self.mode][1])
