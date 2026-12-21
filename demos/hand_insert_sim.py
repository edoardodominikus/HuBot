"""Contact check of the arm insert step (2026-12-17): the left arm's front and back pinch with the 4 mm balls.

    insert    the drawn tile from where the flip leaves it into a free hand cell
    remove    a hand tile out of the row to the same standing spot

Real calibration, real tile size, SO-101 servo actuators, offline. Both moves are the poses scripts/hand_pick plans, in
the steps the real run sends (scripts/hand_carry). The errors are what the real arm would add and nobody corrected:
    side      mm along the row between the tile and the middle of the hole when it comes down
    grip      mm along the row between the balls and the tile's middle when the jaws close
    turn      degrees the tile stood turned before it was gripped
    hole      mm between the two neighbours (24 on the printed 23 mm cells, 22.6 when the row is packed)

    python -m demos.hand_insert_sim --out DIR [--workers 4] [--quick]       (submit through jobs/hand_insert_sim.sh)
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
from scripts import hand_carry as hc  # noqa: E402
from scripts import hand_pick as hp  # noqa: E402
from scripts.real_arm_model import ARM, CPR, GRIPPER_RAW_ZERO, JAW_TIP, RealArmModel  # noqa: E402
from xlerobot_mahjong.robot import add_jaw_pins  # noqa: E402

BALL_FROM_TIP, BALL_OUT = 0.0015, 0.004        # flip_tile.BALL_FROM_TIP, BALL_PROTRUDE
STAND = np.array([-56.0, 87.0])                # web_turn FLIP_MM + STAND_OFF_MM
SQUEEZE = 25                                   # counts past contact, as the flip
DT = 0.001                    # 0.002 threw a tile out of the row in 1 of 88 runs


def tile_xml(name, x, y, yaw, friction, colour):
    """A tile standing on its end, mass as hu_sim. Sharp edges: stricter than the real rounded ones, and a bevelled mesh
    creeps over the table by itself in MuJoCo."""
    h = np.radians(yaw) / 2
    return (f'<body name="{name}" pos="{x / 1000:.5f} {y / 1000:.5f} 0.0151" quat="{np.cos(h):.6f} 0 0 {np.sin(h):.6f}"><freejoint/>'
            f'<geom name="{name}" type="box" size="0.007 0.011 0.015" mass="0.014" friction="{friction} 0.005 0.0001" condim="4" '
            f'solref="0.004 1" rgba="{colour} 1"/></body>')


def build(model, tiles, mu_ball, mu_tile, torsion):
    bodies = "".join(tile_xml(n, *t, mu_tile, "0.2 0.5 0.9" if n == "held" else "0.95 0.94 0.88") for n, t in tiles.items())
    spec = mujoco.MjSpec.from_string(f"""<mujoco><compiler angle="radian"/>
  <option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <worldbody><light pos="0 0 1"/><geom name="table" type="box" size="0.4 0.4 0.015" pos="0 0 -0.015" friction="0.4 0.005 0.0001"/>
  <camera name="front" pos="0.16 0.10 0.13" xyaxes="-0.1 1 0 -0.55 -0.05 0.8" fovy="50"/>{bodies}</worldbody></mujoco>""")
    arm = mujoco.MjSpec.from_file(str(ROOT / "assets/robots/robotstudio_so101/so101.xml"))
    add_jaw_pins(arm, {"radius_m": 0.002, "protrude_m": BALL_OUT, "fixed_z_m": JAW_TIP[2] + BALL_FROM_TIP,
                       "moving_y_m": -0.0745 + (JAW_TIP[2] + BALL_FROM_TIP + 0.0975), "friction": mu_ball,
                       "torsional": torsion, "condim": 4})
    frame = spec.worldbody.add_frame()
    frame.pos = model.base.tolist()
    spec.attach(arm, frame=frame, prefix="left_")
    m = spec.compile()
    return m


def dashboard_up():
    """The real dashboard (scripts/play_table.py) is running: this computer then belongs to the arms."""
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = p.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"python" in args[0] and any(a.endswith((b"play_table.py", b"scripts.play_table")) for a in args[1:4]):
            return True
    return False


def run(case, video=None):
    while dashboard_up():
        time.sleep(5)
    c = dict(dict(kind="insert", slot="H17", side=0.0, grip=0.0, turn=0.0, hole=24.0, mu_ball=1.0, mu_tile=0.4, torsion=0.0,
                  depth=0.0), **case)
    model = RealArmModel(arm="left")
    spots = hp.hand_positions(23.0)
    n0 = int(c["slot"][1:])
    cell = spots[c["slot"]]
    # the neighbours stand `hole` apart around the cell, the rest follow at the touching pitch on each side
    row = {}
    for n in range(max(1, n0 - 4), min(16 if n0 == 17 else 17, n0 + 4) + 1):
        if n != n0:
            s = np.sign(n - n0)
            row[f"H{n:02}"] = np.array([cell[0], cell[1] + s * (c["hole"] / 2 + 11 + (abs(n - n0) - 1) * 22.3)])
    insert = c["kind"] == "insert"
    if c['kind'] == 'widen':
        return run_widen(case, c, model, cell, n0, video)
    if c['kind'] == 'real':
        return run_real(case, c, model, cell, n0, video)
    # at the open end there is no second neighbour: the first one stands where the hole says
    src, dst = (STAND, cell) if insert else (cell, STAND)
    near = list(row.values())
    tiles = {k: (*v, 0.0) for k, v in row.items()}
    tiles["held"] = (src[0] + c["depth"], src[1] + c["grip"], c["turn"])
    plan = hc.plan(model, src, dst, near)
    if not plan.ok:
        return dict(case, ok=False, why=f"plan: {plan.reason}")
    take, put = plan.take, plan.put
    m = build(model, tiles, c["mu_ball"], c["mu_tile"], c["torsion"])
    d = mujoco.MjData(m)
    jadr = [m.joint(f"left_{n}").qposadr[0] for n in (*ARM, "gripper")]
    act = [m.actuator(f"left_{n}").id for n in (*ARM, "gripper")]
    grip_q = lambda raw: (raw - GRIPPER_RAW_ZERO) / CPR
    frames, state = [], dict(next=0.0, phase="start")
    ren = mujoco.Renderer(m, 480, 640) if video else None

    names = {m.body(k).id: k for k in tiles}
    touched = {}

    def tick(n=1):
        for _ in range(n):
            mujoco.mj_step(m, d)
            for k in range(d.ncon):
                a, b = m.geom_bodyid[d.contact[k].geom1], m.geom_bodyid[d.contact[k].geom2]
                for t, o in ((a, b), (b, a)):
                    if names.get(t, "held") != "held" and (names.get(o) == "held" or m.body(o).name.startswith("left_")):
                        touched.setdefault(f"{names[t]} by {names.get(o) or m.body(o).name}", state["phase"])
            if ren and d.time >= state["next"]:
                state["next"] += 1 / 25
                ren.update_scene(d, camera="front")
                frames.append(ren.render().copy())

    def go(q, g, speed=60.0):
        a, b = d.ctrl[act].copy(), np.r_[q, g]
        n = max(120, int(np.abs(b[:5] - a[:5]).max() * CPR / speed / DT))
        for k in range(1, n + 1):
            s = k / n
            d.ctrl[act] = a + (b - a) * s * s * (3 - 2 * s)
            tick()

    def tip_pose(mid_fixed, z, roll, seed):
        q, err, _ = model.ik(np.r_[mid_fixed, z] / 1000, roll, seed)
        return q

    q_take, q_put = model.q(take.raw_grip), model.q(put.raw_grip)
    open_g = grip_q(take.open_raw)
    fix = np.asarray(model.tip(q_take))[:2] * 1000
    f, mv = model.jaw_tips(q_take, take.open_raw)
    u = (mv - f)[:2] / np.linalg.norm((mv - f)[:2])                    # from the fixed jaw to the moving one
    q = model.q(take.raw_above)
    d.qpos[jadr] = np.r_[q, open_g]
    d.ctrl[act] = np.r_[q, open_g]
    mujoco.mj_forward(m, d)
    tick(500)
    start = {k: d.body(k).xpos.copy() * 1000 for k in tiles}
    state['phase'] = 'down'
    for z in hc.DOWN_MM:
        q = tip_pose(fix, z, q_take[4], q)
        go(q, open_g)
    held = m.body("held").id
    jaws = {m.body("left_gripper").id, m.body("left_moving_jaw_so101_v1").id}
    g, contact = open_g, None
    state['phase'] = 'close'
    while g > grip_q(2090):
        g -= 0.003
        d.ctrl[act[5]] = g
        tick(10)
        touch = set()
        for k in range(d.ncon):
            a, b = m.geom_bodyid[d.contact[k].geom1], m.geom_bodyid[d.contact[k].geom2]
            if held in (a, b):
                touch.add(b if a == held else a)
        if jaws <= touch:
            contact = float(d.qpos[jadr[5]])
            break
    if contact is None:
        return dict(case, ok=False, why="the jaws never met the tile")
    hold = contact - SQUEEZE / CPR
    go(q, hold)
    state['phase'] = 'lift'
    for z in (30, 45, hc.CARRY_MM):
        q = tip_pose(fix, z, q_take[4], q)
        go(q, hold)
    tick(800)
    pos = d.body("held").xpos * 1000
    R = d.body("held").xmat.reshape(3, 3)
    lifted = bool(pos[2] > 45)
    hang = float(np.degrees(np.arcsin(np.clip(R[1, 2], -1, 1))))      # sideways lean in the jaws
    if not lifted:
        return dict(case, ok=False, why="not lifted", z=round(float(pos[2]), 1))
    # the held tile lies against the fixed ball: put THAT over the middle of the target
    ff, mm_ = model.jaw_tips(q_put, put.open_raw)
    w = (mm_ - ff)[:2] / np.linalg.norm((mm_ - ff)[:2])
    goal = np.asarray(dst, float) + (0.0, c["side"]) - w * (hp.BALL_MM["left"] + hp.THICK_MM / 2)
    state['phase'] = 'carry'
    for q in plan.path:
        go(q, hold, 100)
    q = tip_pose(goal, hc.CARRY_MM, q_put[4], q)
    go(q, hold)
    tick(600)
    carried = {k: float(np.hypot(*(d.body(k).xpos * 1000 - start[k])[:2])) for k in row}
    state['phase'] = 'set'
    for z in hc.SET_MM:
        q = tip_pose(goal, z, q_put[4], q)
        go(q, hold)
    tick(300)
    opened = grip_q(put.open_raw)
    state['phase'] = 'release'
    go(q, opened)
    q = tip_pose(goal - w * hc.BACK_OFF_MM, hp.PINCH_Z_MM + 1, q_put[4], q)         # the fixed ball off the tile before rising
    go(q, opened)
    for z in (35, hp.ABOVE_Z_MM):
        q = tip_pose(goal - w * hc.BACK_OFF_MM, z, q_put[4], q)
        go(q, opened)
    tick(800)
    out, ok = {}, True
    for k in tiles:
        p, R = d.body(k).xpos * 1000, d.body(k).xmat.reshape(3, 3)
        ref = np.r_[dst, 15.0] if k == "held" else start[k]
        out[k] = dict(off=(p - ref)[:2].round(1).tolist(), upright=round(float(R[2, 2]), 3),
                      yaw=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 1))
        if R[2, 2] < 0.99 or abs(p[2] - 15) > 1.5:
            ok = False
    push = max((float(np.hypot(*out[k]["off"])) for k in row), default=0.0)
    if video:
        import cv2
        vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
        for fr in frames:
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        vw.release()
    return dict(case, ok=ok, held=out["held"], hang_deg=round(hang, 1), neighbours_moved_mm=round(push, 1),
                moved_before_set_down_mm=round(max(carried.values(), default=0.0), 1), facing=plan.facing, touched=touched,
                fallen=[k for k in out if out[k]["upright"] < 0.99], seconds=round(d.time, 1))


class SimServer:
    """The motor server's answers, with the simulated arm behind them."""

    def __init__(self, m, d, pos):
        self.m, self.d, self.calls = m, d, []
        self.jadr = [m.joint(f"left_{n}").qposadr[0] for n in (*ARM, "gripper")]
        self.act = [m.actuator(f"left_{n}").id for n in (*ARM, "gripper")]
        self.hello = dict(ok=True, ranges={**{j: [300, 3800] for j in ARM}, "gripper": [2047, 2998]},
                          grasp=dict(descend_speed_raw_per_s=20, contact_lag_delta_raw=20))   # motion.json
        self.model, self.zero = None, GRIPPER_RAW_ZERO
        self.start = dict(pos, gripper=2080)
        self.held_at = None

    def attach(self, model):
        self.model = model
        self.hello["ranges"].update({j: list(model.ranges[j]) for j in ARM})
        self.d.qpos[self.jadr] = self.d.ctrl[self.act] = np.r_[model.q(self.start), (2080 - self.zero) / CPR]
        mujoco.mj_forward(self.m, self.d)
        self.hello["pos"] = self.pos()

    def pos(self):
        raw = self.model.zero + self.model.sign * self.d.qpos[self.jadr[:5]] * CPR
        return {**{j: int(round(v)) for j, v in zip(ARM, raw)}, "gripper": int(round(self.d.qpos[self.jadr[5]] * CPR + self.zero))}

    def drive(self, goal, speed):
        a, b = self.d.ctrl[self.act].copy(), np.asarray(goal, float)
        n = max(200, int(np.abs(b - a).max() * CPR / speed / DT))
        for k in range(1, n + 1):
            t = k / n
            self.d.ctrl[self.act] = a + (b - a) * t * t * (3 - 2 * t)
            mujoco.mj_step(self.m, self.d)
        for _ in range(250):
            mujoco.mj_step(self.m, self.d)

    def call(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == "move":
            self.drive(np.r_[self.model.q(kw["goal"]), self.d.ctrl[self.act[5]]], kw.get("speed") or 150)     # multi_joint.max_speed_raw_per_s
        if cmd == "gripper":
            # Closing goals are the real gripper's counts (flip_tile: balls touch at BALL_TOUCH_RAW, BALL_MM_PER_COUNT),
            # opening goals the arm model's. The real servo stalls at its torque cap: here once both balls press the tile.
            from scripts.web_flip import flip_module
            ft = flip_module()
            g, goal = float(self.d.ctrl[self.act[5]]), (kw["goal"] - self.zero) / CPR
            if kw.get("torque_limit"):        # arm_server: the cap stays until another one is set
                self.m.actuator_forcerange[self.act[5]] = np.array([-1, 1]) * 2.94 * kw["torque_limit"] / 1000
            if self.held_at is not None and kw["goal"] < self.held_at[0]:
                # the squeeze goal lies inside the tile: the real servo then presses at its torque cap. The simulated
                # contact is soft and would let the jaw reach a goal that near, holding with a twentieth of the force
                goal = self.held_at[1] - 0.3
            stalled = False
            while abs(goal - g) > 1e-6:
                g += float(np.clip(goal - g, -0.003, 0.003))
                self.d.ctrl[self.act[5]] = g
                for _ in range(10):
                    mujoco.mj_step(self.m, self.d)
                if kw.get("torque_limit") and self.held_at is None and self.both_on():
                    stalled = True
                    break
            if stalled:
                fixed, moving = (self.d.geom_xpos[self.m.geom(f"left_{n}_jaw_pin").id] for n in ("fixed", "moving"))
                gap = float(np.linalg.norm(fixed - moving)) - 0.004
                self.held_at = (int(round(ft.BALL_TOUCH_RAW + gap / ft.BALL_MM_PER_COUNT)), g)
                return dict(ok=True, pos=self.held_at[0], stalled=True)
            if kw["goal"] > self.zero + 150:
                self.held_at = None
            return dict(ok=True, pos=self.held_at[0] if self.held_at else self.pos()["gripper"], stalled=False)
        return dict(ok=True, pos=self.pos(), temps={})

    def gap_per_rad(self):
        """m of ball gap per radian of the jaw, here."""
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        out = []
        for dq in (0.0, 0.01):
            d.qpos[self.jadr[5]] = self.d.qpos[self.jadr[5]] - dq
            mujoco.mj_kinematics(self.m, d)
            out.append(np.linalg.norm(d.geom_xpos[self.m.geom("left_fixed_jaw_pin").id] - d.geom_xpos[self.m.geom("left_moving_jaw_pin").id]))
        return (out[0] - out[1]) / 0.01

    def both_on(self):
        held = self.m.body("held").id
        pins = {self.m.geom(f"left_{n}_jaw_pin").id for n in ("fixed", "moving")}
        touch = set()
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            if held in (self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]):
                touch |= {c.geom1, c.geom2} & pins
        return touch == pins

    def stop(self):
        pass

    close = stop


def run_real(case, c, model, cell, n0, video=None):
    """scripts/hand_insert.HandCarry itself, on the simulated arm. Only the two cameras are replaced: what the wrist
    camera measures is where the tiles are, plus noise and an arm model error of `bias` mm."""
    from types import SimpleNamespace
    from scripts import grasp_tile as gt
    from scripts import hand_insert as hi
    from scripts import hand_row, hu_push
    rng = np.random.default_rng(c.get("seed", 0))
    insert = c["move"] == "insert"
    row = {f"H{n:02}": (cell[0] + rng.uniform(-1, 1), cell[1] + np.sign(n - n0) * (c["hole"] / 2 + 11 + (abs(n - n0) - 1) * 22.3), 0.0)
           for n in range(1, 18) if n != n0}
    src = np.array([STAND[0] + rng.uniform(-3, 3), STAND[1] + rng.uniform(-3, 3)]) if insert else np.array(cell)
    tiles = dict(row, held=(*src, rng.uniform(-4, 4) if insert else 0.0))
    m = build(model, tiles, c["mu_ball"], c["mu_tile"], c["torsion"])
    d = mujoco.MjData(m)
    server = SimServer(m, d, hu_push.rest_raw("left"))
    server.attach(model)
    bias = np.array([c.get("bias", 0.0), -c.get("bias", 0.0)])     # table minus model
    xy = {k: np.array(v[:2]) for k, v in tiles.items()}
    nominal = np.array([0.0, c["side"]])

    def measure(_model, _frame, _q, centre, **_kw):
        now = {k: d.body(k).xpos[:2] * 1000 - c.get("true_bias", 0.0) for k in tiles}
        near = sorted((v for v in now.values() if abs(v[0] - centre[0]) < 14 and abs(v[1] - centre[1]) < 60), key=lambda v: -v[1])
        noise = lambda: float(rng.normal(0, 0.3))
        out, cuts = [], []
        for k, v in enumerate(near):
            hi_, lo_ = v[1] + 11 + noise(), v[1] - 11 + noise()
            out.append(dict(lo=lo_, hi=hi_, x=v[0] + noise()))
            if k == 0 or near[k - 1][1] - v[1] > 24:
                cuts.append((hi_, "top"))
            if k == len(near) - 1 or v[1] - near[k + 1][1] > 24:
                cuts.append((lo_, "bottom"))
            else:
                cuts.append((lo_, "line"))
        inside = lambda a, b: np.mean([any(abs(y - v[1]) < 11 for v in near) for y in np.linspace(a, b, 50)])
        return dict(tiles=out, cuts=cuts, cover=lambda a, b: (1.0, float(inside(a, b))))
    hand_row.measure = measure
    server_moves = server.calls
    gt.ArmClient = lambda *a, **k: server
    j = hi.HandCarry.__new__(hi.HandCarry)
    j.a, j.arm, j.model = SimpleNamespace(auto=True, dry_run=False, direct=True), "left", model
    j.poses = json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())
    j.jaws_touch = gt.JAWS_TOUCH_BY_ARM["left"]
    j.torque_on = j.stop_requested = j.extended = j.completed = j.holding = False
    j.pos_raw, j.q, j.temps, j.fast, j.max_move, j.events = None, None, {}, False, 10000, []
    j.trim, j.pan_lead, j.pan_goal = {k: 0.0 for k in hu_push.TRIM_JOINTS}, 0, None
    j.avoid = j.planner = None
    said = []
    j.say = lambda t: said.append(t)
    j.log = lambda e: j.events.append(e)
    j.snapshot = lambda *a, **k: None
    j.wrist_frame = lambda *a, **k: None
    j.gate = lambda *a, **k: "c"
    j.dwell = lambda: [mujoco.mj_step(m, d) for _ in range(int(hi.DWELL_S / DT))]
    j.check_temps = lambda *a, **k: None
    j.release = lambda: None
    j.kind = c["move"]
    j.source_mm = xy["held"] + bias + nominal
    j.target_mm = np.array(cell) if insert else STAND.copy()
    j.others = {k: v for k, v in xy.items() if k != "held"}
    start = {k: d.body(k).xpos.copy() * 1000 for k in tiles}
    why = None
    try:
        j.sequence()
    except Exception as exc:
        why = f"{type(exc).__name__}: {exc}"
    for _ in range(500):
        mujoco.mj_step(m, d)
    goal = np.r_[cell if insert else STAND, 15.0]
    up = {k: float(d.body(k).xmat[8]) for k in tiles}
    off = (d.body("held").xpos * 1000 - goal)[:2].round(1).tolist()
    moved = max(float(np.hypot(*(d.body(k).xpos * 1000 - start[k])[:2])) for k in row)
    R = d.body("held").xmat.reshape(3, 3)
    good = bool(why is None and min(up.values()) > 0.99 and max(map(abs, off)) < 7)
    return dict(case, ok=good, why=why, held=dict(off=off, yaw=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 1)),
                neighbours_moved_mm=round(moved, 1), fallen=[k for k in up if up[k] < 0.99], last=said[-2:],
                moves=sum(cmd == "move" for cmd, _ in server_moves), opened=any("widen" in e for e in j.events),
                seconds=round(d.time, 1))


def run_widen(case, c, model, cell, n0, video=None):
    """The closed jaws push the two sides of the whole row (16 tiles) apart."""
    closed = 2080                                      # flip_tile.BALL_CLOSE_RAW
    rng = np.random.default_rng(c.get("seed", 0))
    row = {f"H{n:02}": (cell[0] + c["depth"] + rng.uniform(-1, 1) * c.get("jitter", 0.0), cell[1] + np.sign(n - n0) * (c["hole"] / 2 + 11 + (abs(n - n0) - 1) * 22.3), 0.0)
           for n in range(1, 18) if n != n0}
    edge = cell[1] + c["side"]                         # side: how wrong the hole was measured
    w = hc.widen(model, edge + c["hole"] / 2, edge - c["hole"] / 2, cell[0], closed, c.get("want", hc.HOLE_MM))
    if not w.ok:
        return dict(case, ok=False, why=f"plan: {w.reason}")
    m = build(model, row, c["mu_ball"], c["mu_tile"], c["torsion"])
    d = mujoco.MjData(m)
    jadr = [m.joint(f"left_{n}").qposadr[0] for n in (*ARM, "gripper")]
    act = [m.actuator(f"left_{n}").id for n in (*ARM, "gripper")]
    g = (closed - GRIPPER_RAW_ZERO) / CPR
    d.qpos[jadr] = d.ctrl[act] = np.r_[w.above, g]
    mujoco.mj_forward(m, d)
    lag = 0.0
    for q in [w.above, *w.down, *w.push, *w.down[::-1], w.above]:
        a, b = d.ctrl[act].copy(), np.r_[q, g]
        n = max(120, int(np.abs(b - a).max() * CPR / 60 / DT))
        for k in range(1, n + 1):
            d.ctrl[act] = a + (b - a) * k / n
            mujoco.mj_step(m, d)
            lag = max(lag, float(np.abs(d.ctrl[act][[0, 4]] - d.qpos[jadr][[0, 4]]).max()) * CPR)
    for _ in range(600):
        mujoco.mj_step(m, d)
    P = {k: d.body(k).xpos * 1000 for k in row}
    up = {k: float(d.body(k).xmat[8]) for k in row}
    hole = P[f"H{n0 + 1:02}"][1] - P[f"H{n0 - 1:02}"][1] - 22
    return dict(case, ok=bool(min(up.values()) > 0.99 and hole >= hc.HOLE_MIN_MM), hole_after=round(float(hole), 1), jaws_mm=w.width_mm,
                middle_moved=round(float((P[f"H{n0 + 1:02}"][1] + P[f"H{n0 - 1:02}"][1]) / 2 - cell[1]), 1),
                ends_moved=[round(float(P[k][1] - row[k][1]), 1) for k in ("H17", "H01")], pan_lag_counts=round(lag, 1),
                fallen=[k for k in up if up[k] < 0.99], seconds=round(d.time, 1))


def cases(quick=False):
    """H05 to H15: the wrist cannot bring a tile from the flip spot to H16 or H17 with its face still toward HuBot."""
    if quick:
        return [dict(slot="H14", hole=26.0), dict(slot="H10"), dict(kind="remove", slot="H10", hole=22.6)]
    out, every = [], [f"H{n:02}" for n in range(5, 16)]
    for slot in every:                                                             # which cells the arm can serve
        for x in (dict(), dict(side=1.5), dict(side=-1.5), dict(grip=1), dict(grip=-1), dict(grip=1, side=1), dict(grip=-1, side=-1),
                  dict(side=1, turn=5), dict(side=-1, turn=-5), dict(mu_ball=0.6), dict(torsion=0.0005, grip=1),
                  dict(grip=1.5), dict(grip=-1.5), dict(grip=1, side=-1), dict(grip=-1, side=1)):
            out.append(dict(slot=slot, hole=29.5, **x))
        for x in (dict(), dict(grip=1), dict(grip=-1), dict(hole=22.1), dict(hole=24.0), dict(hole=28.0, grip=1), dict(mu_ball=0.6),
                  dict(mu_tile=0.6), dict(depth=1.5), dict(depth=-1.5)):
            out.append(dict(dict(kind="remove", slot=slot, hole=22.6), **x))
        for x in (dict(), dict(side=1), dict(side=-1), dict(hole=22.6), dict(hole=26.0), dict(mu_tile=0.6), dict(depth=2), dict(depth=-2)):
            out.append(dict(dict(kind="widen", slot=slot, hole=24.0), **x))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--widen", action="store_true", help="only the opening of the hole, row tiles off line")
    ap.add_argument("--real", type=int, default=0, help="run scripts/hand_insert.HandCarry itself, this many times per cell")
    ap.add_argument("--video", action="store_true", help="one video per case (with --quick)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo, rows = cases(a.quick), []
    if a.widen:
        todo = [dict(kind="widen", slot=slot, hole=22.6, jitter=j, seed=k, want=w) for slot in ("H07", "H09", "H12", "H15")
                for j in (0.0, 1.0) for w in (31.0, 29.5) for k in range(5)]
    if a.real:
        todo = [dict(kind="real", move=move, slot=f"H{n:02}", hole=hole, seed=k, bias=(k % 3 - 1) * 4.0, side=(k % 5 - 2) * 0.5) for n in range(7, 16) for k in range(a.real)
                for move, hole in (("insert", 24.0), ("insert", 22.6), ("remove", 22.6))]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(run, c, out / f"{i}.mp4" if a.video else None): c for i, c in enumerate(todo)}
        for n, j in enumerate(as_completed(jobs), 1):
            try:
                r = j.result()
            except Exception as exc:
                r = dict(jobs[j], ok=False, why=f"{type(exc).__name__}: {exc}")
            rows.append(r)
            print(f"progress {n}/{len(todo)}", flush=True)
            print(json.dumps(r), flush=True)
            (out / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    main()
