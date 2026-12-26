"""Time one right arm pick and place (the real W02 job of run 20261216-141706) with the real grasp_tile code, the real
Arm.move code and the fitted servo model, without operator waits. Offline: no cameras, no motors.
    python predict.py CODE.py '{"multi_joint":{...}}'      CODE.py: grasp_tile.orig.py or grasp_tile.new.py"""
import sys, os, json, copy, types, time, importlib.util, tempfile, builtins
from unittest import mock
import numpy as np
sys.dont_write_bytecode = True
import simserver as ss
SB = ss.HERE + "/sandbox"; sys.path[:0] = [SB, SB + "/scripts"]
RUN = "/mnt/hdd/mahjongbot/grasp_runs/20261216-141706-grasp/"
def merge(a, b):
    for k, v in b.items(): a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a

def run(code, over=None, verbose=False, dest_shift=(3.0, -1.0), attrs=None, hook=None):
    from real_arm_model import RealArmModel, ARM
    spec = importlib.util.spec_from_file_location("gt_under_test", code); src = open(code).read()
    gt = types.ModuleType("gt_under_test"); gt.__file__ = SB + "/scripts/grasp_tile.py"; sys.modules["gt_under_test"] = gt
    exec(compile(src, code, "exec"), gt.__dict__)
    for k, v in (attrs or {}).items(): setattr(gt, k, v)
    prof = merge(copy.deepcopy(ss.PROFILE), over or {}); clk = ss.Clock()
    ss.mp.check_profile(prof, json.load(open("/mnt/linux-data/edoardo/Projects/S0101-ARM/so101_workspace/configs/calibration/so101_right.json")))
    sel = json.load(open(RUN + "events.json")); lay = next(e["layout_target"] for e in sel if "layout_target" in e)
    model = RealArmModel(arm="right"); model.base = np.array([-252.22, -185.16, 9.45]) / 1000
    phases = []
    class Client:
        def __init__(s, log, arm="left"):
            s.start = {"shoulder_pan": 2138, "shoulder_lift": 958, "elbow_flex": 3140, "wrist_flex": 1891, "wrist_roll": 2048}
            s.arm = ss.SimArm(s.start, prof, clk); s.g = 1926; s.held = False; s.log = log; s.calls = []
            s.hello = dict(ok=True, pos=dict(s.start, gripper=1926), grasp=prof["grasp"], ranges=dict(gripper=[1918, 2567]))
        def grip(s, goal):
            v = prof["grasp"]["gripper_speed_raw"]; a = s.g; stall = False
            if goal < s.g and s.closing_on: goal2 = max(goal, 2022); stall = goal2 > goal
            else: goal2 = goal
            s.g = goal2 if stall else goal2 + (8 if goal2 < a else -8) if abs(goal2 - a) > 10 else a
            dur = ss.gripper_seconds(abs(goal2 - a), v, stall) if abs(goal2 - a) > 3 else (1.0 if stall else 0.1)
            return dict(pos=int(s.g), goal=int(goal), reached=not stall, stalled=stall), dur
        closing_on = False
        def call(s, cmd, **kw):
            t = clk.t; r = {}
            if cmd == "temps": clk.t += .008; r = dict(ok=True, temps={j: 38 for j in list(ARM) + ["gripper"]})
            elif cmd == "enable": clk.t += .04; r = dict(ok=True, pos=dict(s.start, gripper=s.g))
            elif cmd == "positions": r = dict(ok=True, pos=dict(s.arm.positions(), gripper=s.g))
            elif cmd == "release": clk.t += .02; r = dict(ok=True)
            elif cmd == "gripper":
                if kw.get("torque_limit"): s.closing_on = True
                out, dur = s.grip(kw["goal"]); clk.t += dur; r = dict(out, ok=True)
                if kw["goal"] > 2100: s.closing_on = False
            elif cmd == "move":
                n0 = len(s.arm.samples); g = None
                if "gripper" in kw: assert not kw.get("contact"); g, dur = s.grip(kw["gripper"])
                try: pos = s.arm.move({j: int(kw["goal"][j]) for j in ARM}, ss.Never(), speed=kw.get("speed"), contact=kw.get("contact"), settle=kw.get("settle", True)); r = dict(ok=True, pos=pos)
                except ss.mp.Contact as e: s.arm.command({j: int(v) for j, v in s.arm.positions().items()}); r = dict(ok=False, contact=True, reason=str(e), pos=s.arm.positions())
                except ss.mp.Stop as e: r = dict(ok=False, stop=True, reason=str(e), pos=s.arm.positions())
                if g is not None: clk.t = max(clk.t, t + dur); r["gripper"] = g
                r["pos"]["gripper"] = int(s.g); S = s.arm.samples[n0:]
                z = [model.tip(model.q(x["pos"]))[2] * 1000 for x in S[::3]]
                lag = max(abs(x["pos"][j] - x["goal"][j]) / L for x in S for j, L in zip(ARM, (80, 100, 110, 80, 80)))
                phases.append((clk.t - t, f"move v{kw.get('speed') or prof['multi_joint']['max_speed_raw_per_s']:.0f} {'contact ' if kw.get('contact') else ''}{'settled' if kw.get('settle', True) else 'no settle'}{' +gripper' if g else ''} tip {z[0]:.0f}->{z[-1]:.0f} min {min(z):.0f} mm, lag {lag:.2f}"))
            else: raise AssertionError(cmd)
            if cmd in ("gripper",): phases.append((clk.t - t, f"gripper to {r['pos']}"))
            assert r.get("ok") or r.get("contact") or r.get("stop")
            s.calls.append((cmd, kw)); s.log({"call": dict(kw, cmd=cmd, id=0), "reply": dict(r)}); return r
        def stop(s): pass
        def close(s): pass
    fr = np.zeros((720, 1280, 3), np.uint8)
    class Feed:
        def get(s): return fr, clk.t
        def wait_newer(s, t, timeout=5): clk.t += .03; return fr
    args = types.SimpleNamespace(dry_run=False, grasp=True, open_raw=2300, tile_width=22.0, grip_torque=15.0, grip_squeeze=15, auto=True, arm="right", place_mm=[-0.4, -65.6],
        selected=dict(target_id="W02", geometry=dict(center_mm=lay["center_mm"], yaw_deg=lay["yaw_deg"]), layout={k: lay[k] for k in ("kind", "slot", "layer", "grip_mm", "match")}))
    tile = dict(x_mm=-29.7, y_mm=-186.8, yaw_deg=-88.0)
    def fit(*a, **k): clk.t += .05; return [dict(tile)], None, None
    def slot(*a, **k): clk.t += .25; return dict(tile), dict(shift_mm=[-1.9, 3.0], table_mm=[-31.7, -183.8], yaw_deg=-1.0, margin_mm=.33)
    def servo(self, f, t): clk.t += .21; return dict(x_mm=-30.7, y_mm=-185.8, yaw_deg=-88.0)
    def dest(m, f, q, d, h, p=None): clk.t += .29; return np.asarray(d, float) + dest_shift, dict(shift_mm=[-3, 1])
    vt = types.SimpleNamespace(monotonic=clk.now, sleep=clk.sleep, strftime=time.strftime)
    tmp = tempfile.mkdtemp(); os.environ["MAHJONG_RUNS_DIR"] = tmp
    real_print = builtins.print
    with mock.patch.object(gt, "ArmClient", Client), mock.patch.object(gt, "time", vt), mock.patch.object(gt, "fit_tile_wrist", fit), mock.patch.object(gt, "wall_slot_check", slot), \
         mock.patch.object(gt, "destination_check", dest), mock.patch.object(gt.Grasp, "wall_servo_target", servo), mock.patch.object(gt.Grasp, "remember_slot_shift", lambda *a: None), mock.patch.object(gt.cv2, "imwrite", lambda *a: True):
        job = gt.Grasp(args, model, None, (Feed(), Feed()))
        job.snapshot = lambda n: clk.sleep(.12)
        if hook: hook(job, gt)
        job.keys.put("c"); builtins.print = lambda *a, **k: None
        try: job.run()
        finally: builtins.print = real_print
    ok = any("tile moved" in str(e.get("status")) for e in job.events) and not job.torque_on
    if verbose:
        for d, s in phases: print(f"  {d:5.1f}  {s}")
    if not ok: print("  NOT COMPLETE:", [e["status"] for e in job.events if "status" in e][-4:])
    return clk.t, phases, job

if __name__ == "__main__":
    t, p, j = run(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else None, verbose=True)
    print(f"total {t:.1f} s (moves {sum(d for d, s in p if s.startswith('move')):.1f}, gripper alone {sum(d for d, s in p if s.startswith('gripper')):.1f})")
