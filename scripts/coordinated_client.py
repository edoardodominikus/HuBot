"""The real motor client with two arm coordination (2026-12-17, dashboard flag --two-arm-coordinator, off by default).

When the dashboard starts with the flag, `install` replaces scripts.grasp_tile.ArmClient by CoordinatedArmClient, so
every run the website starts (grasp, hu push, park, flip, take, default position, calibration sweep) asks
scripts/arm_coordinator.py before each motion command, whichever code path builds its motor client. Nothing here
opens a motor bus of its own or moves anything by itself: it only stands between a run and the motor server the
run starts anyway.

1. `move` and `traj`: the planned joint path is checked against the other arm (its reserved path while it moves,
   where it stands otherwise), reserved, sent, and given back when the reply comes. A refusal is answered like a
   motor server error, a stop like a motor server stop: the command is never sent unchecked.
2. `stream_start` (live streaming, teleop) is refused: its path is not known in advance.
3. A stop reply (the operator's stop, a fault) stops the other arm too (Coordinator.stop_all and its callbacks).
   One exception: a settle miss that the run is about to recover (grasp_tile.Grasp.recover_settle) stops the other
   arm only when the recovery fails. While both arms work this needs "two_arm_approved" in settle_recovery.json.
4. Read only commands (enable, positions, temps, gripper, freeze, stop, release, record_*) pass through unchanged.

Turning the flag on is not a go for any run. Two runs at once on the real arms need the
MAHJONG_DUAL_ARM_ARCHITECTURE.md section 6.4 entry tests first, each with the operator's go."""
import json
import time

from scripts import arm_coordinator as ac

MOTION_CMDS = ("move", "traj")
REFUSED_CMDS = ("stream_start",)
MOVE_SLACK_S = 0.3          # planned duration of a move: 1.5 x the longest joint distance at the speed, plus this


class Setup:
    """What every coordinated client of this process uses (set once by install)."""
    co = None
    model_of = None          # callable(arm) -> the arm's model (the dashboard's calibrated model)
    real_client = None       # the original grasp_tile.ArmClient
    gt = None


def plan_of(cmd, kw, q_now, raw_now, model, cfg):
    """(times s, model poses) of a move or traj command, starting at q_now (as demos/dual_turn.CoordArm)."""
    arm_joints = model_joints()
    if cmd == "move":
        mj = cfg["multi_joint"]
        v = min(float(kw.get("speed") or mj["max_speed_raw_per_s"]), float(mj["max_speed_raw_per_s"]))
        goal = {j: float(kw["goal"][j]) for j in arm_joints}
        dist = max(abs(goal[j] - float(raw_now[j])) for j in arm_joints)
        return ac.smoothstep_poses(q_now, model.q(goal), 1.5 * dist / v + MOVE_SLACK_S)
    pts = kw["points"]
    dt = float(kw["dt"])
    return [k * dt for k in range(len(pts) + 1)], [q_now] + [model.q(p["q"]) for p in pts]


def model_joints():
    from scripts.real_arm_model import ARM
    return ARM


def make_client_class(real_client):
    class CoordinatedArmClient(real_client):
        """grasp_tile.ArmClient that asks the coordinator before every motion command."""
        coordinated = True
        defer_settle = False          # set by Grasp._settled for one call: a settle miss it is about to recover

        def other_arm_active(self):
            return any(Setup.co.state.get(a) == "active" for a in Setup.co.arms if a != self.arm)

        def stop_others(self, reason):
            """The recovery of a deferred settle miss failed: the stop that was held back."""
            Setup.co.stop_all(self.arm, reason)

        def __init__(self, log, arm="left", **kw):
            if Setup.co is None:
                raise RuntimeError("two arm coordination is not set up")
            super().__init__(log, arm, **kw)
            self.arm = arm
            self.model = Setup.model_of(arm)
            self.cfg = json.loads((Setup.gt.WS / Setup.gt.MOTION_BY_ARM[arm]).read_text())
            self.raw = None
            self._remember(getattr(self, "hello", None) or {})

        def _remember(self, r):
            pos = (r or {}).get("pos") if isinstance(r, dict) else None
            # a gripper command answers with the jaw position alone (an int): 2026-12-17 12:5x a default position
            # run stopped with "argument of type 'int' is not iterable" here. Only a full arm reading counts.
            if isinstance(pos, dict) and all(j in pos for j in model_joints()):
                self.raw = {j: float(pos[j]) for j in model_joints()}

        def _now(self):
            if self.raw is None:
                self._remember(super().call("positions"))
            if self.raw is None:
                raise ac.Refused("the arm's position is unknown")
            return self.model.q(self.raw), self.raw

        def call(self, cmd, **kw):
            co = Setup.co
            if cmd in REFUSED_CMDS:
                return dict(ok=False, error="coordinator: live streaming is refused while two arm coordination is on")
            if cmd not in MOTION_CMDS:
                r = super().call(cmd, **kw)
                self._remember(r)
                return r
            what = kw.get("label") or cmd
            try:
                q_now, raw_now = self._now()
                times, qs = plan_of(cmd, kw, q_now, raw_now, self.model, self.cfg)
                co.begin(self.arm, times, qs, what=what)
            except ac.Stopped as exc:
                return dict(ok=False, stop=True, reason=f"coordinator: {exc}", pos=self.raw)
            except ac.Refused as exc:
                return dict(ok=False, error=f"coordinator: {exc}", pos=self.raw)
            except Exception as exc:          # a check that cannot run refuses the command (never sent unchecked)
                return dict(ok=False, error=f"coordinator: the check failed ({type(exc).__name__}: {exc})",
                            pos=self.raw)
            try:
                r = super().call(cmd, **kw)
            except BaseException as exc:
                # the arm may be anywhere on the reserved path: keep the reservation and stop the other arm
                co.stop_all(self.arm, f"motor server failed during {what} ({type(exc).__name__})")
                raise
            self._remember(r)
            if self.raw is not None and r.get("pos"):
                co.end(self.arm, self.model.q(self.raw))
            else:                             # no measured end pose: the whole path stays reserved
                co.log("no_end_pose", arm=self.arm, what=what)
            if r.get("stop"):
                reason = str(r.get("reason") or "stop")
                if self.defer_settle and reason.startswith(Setup.gt.SETTLE_MISS):
                    co.log("settle_miss", arm=self.arm, what=what, reason=reason[:200])   # Grasp.recover_settle decides
                else:
                    co.stop_all(self.arm, reason)
            return r

    return CoordinatedArmClient


def install(gt, co, model_of):
    """Replace gt.ArmClient (the dashboard's one grasp_tile copy) by the coordinated client. Returns the class."""
    if getattr(gt.ArmClient, "coordinated", False):
        raise RuntimeError("two arm coordination is already installed")
    Setup.co, Setup.model_of, Setup.real_client, Setup.gt = co, model_of, gt.ArmClient, gt
    gt.ArmClient = make_client_class(gt.ArmClient)
    return gt.ArmClient


def installed(gt):
    return bool(getattr(gt.ArmClient, "coordinated", False)) and Setup.co is not None


def new_coordinator(models):
    """The dashboard's coordinator: real clock, whole path checks."""
    return ac.Coordinator(models, clock_fn=time.monotonic)
