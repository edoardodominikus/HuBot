"""Hu (winning hand) push-down simulation: both arms push our standing hand forward so it falls face up.

    .venv/bin/python scripts/hu_sim.py                       # default: 14 tiles, closed jaws
    .venv/bin/python scripts/hu_sim.py --strategy open --push-z 22 --video

MuJoCo, offline: no hardware. The scene uses the REAL calibration: both arms at their fitted base positions
(configs/real_joint_map*.yaml, the table frame of real_arm_model.py: +X away from us, +Y to our left, table
top z = 0), real tile size (30 x 22 x 14 mm), the SO-101 servo actuators (position control, 2.94 N m), and
each arm's reviewed joint ranges.

The motion is planned with the same pieces as VR teleop: the arm model, the damped least-squares IK, steps of
at most 90% of the approved fast stream speed (180 counts/s), and the same checks on every planned point
(reviewed ranges, gripper and jaws >= --floor-mm above the table, arms >= --gap-mm apart; the gap check runs
live, and an arm whose next step fails it waits, like VR teleop).

Our area: the other three sides belong to the other players. The table is a square of side --table whose
edge on our side is at x = --edge-x (just behind the arm bases); its centre is cx = edge + side/2 (y = 0,
halfway between the arms). A point is ours when it is on our side of both diagonals (x - cx <= -|y|) and
not beyond our stop line (x <= --zone-x, default: the row + 60 mm, room for the fallen tiles). Planned arm points lower than
ZONE_HEIGHT must stay in our area, and every tile must end in it.

Each arm pushes its half of the row (left arm: +Y half, from the outer end inward; right arm: -Y half,
from the middle outward, so the arms move apart).
Per push: above the group behind the tiles -> down to --push-z (jaw tip height) -> forward --push-mm ->
up -> next group. Strategies: "closed" = jaws closed, one tile per push; "open" = jaws open with the jaw
span along the row, about --group tiles per push.

Writes outputs/hu_sim/<stamp>/result.json (per-tile result, zone check, holds), before.png / after.png
and, with --video, hu.mp4 (overhead + side view).
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_arm_model import (  # noqa: E402
    ARM,
    CPR,
    GRIPPER_RAW_ZERO,
    JAW_TIP,
    ROOT,
    WS,
    RealArmModel,
)
from vr_teleop import SPEED_SHARE, bodies, solve_dls  # noqa: E402

TILE = (0.030, 0.022, 0.014)          # length (standing height), width (along the row), thickness (toward us)
TILE_MASS = 0.014
CTRL_DT = 1 / 30
SIM_DT = 0.002
ZONE_HEIGHT = 0.06                    # arm points below this height must stay in our area
LINK_RADIUS = 0.025                   # arm links are treated as this thick around their centre lines
TILE_CLEAR = 0.008                    # arm links stay this far above the standing tiles (except the jaws pushing)
TIP_ZONE = 0.045                      # during a push, arm points this close to the jaw tip may touch tiles
PATH_STEP = 0.002                     # Cartesian path spacing (m) between IK points
ABOVE_Z = 0.050                       # jaw tip height when travelling between pushes (standing tiles are 30 mm)
DIR_WEIGHT = 0.2                      # fingers straight down is a preference (the right arm cannot always)
GRIP = {"left": (2047, 2494), "right": (2046, 2493)}       # closed / open (raw)
REST = {"left": {"shoulder_pan": 2068, "shoulder_lift": 1055, "elbow_flex": 2832, "wrist_flex": 2182, "wrist_roll": 2922},
        "right": {"shoulder_pan": 1990, "shoulder_lift": 1114, "elbow_flex": 3042, "wrist_flex": 2036, "wrist_roll": 2110}}


# Scene ---------------------------------------------------------------------------------------------------
def scene_xml(a, ys):
    L, W, T = TILE
    half = a.table / 2
    cx = a.edge_x + half
    tiles = []
    for i, y in enumerate(ys):
        tiles.append(f"""
    <body name="tile{i}" pos="{a.hand_x:.4f} {y:.4f} {L / 2 + 0.0002:.4f}">
      <freejoint/>
      <geom name="tile{i}" type="box" size="{T / 2} {W / 2} {L / 2}" mass="{TILE_MASS}" rgba="0.96 0.95 0.9 1"
            friction="{a.tile_friction} 0.005 0.0001" solref="0.004 1" condim="4"/>
      <geom name="face{i}" type="box" size="0.0004 {W / 2 - 0.002} {L / 2 - 0.002}" pos="{-T / 2:.4f} 0 0"
            rgba="0.85 0.2 0.15 1" contype="0" conaffinity="0" mass="0"/>
      <geom name="back{i}" type="box" size="{T / 4:.4f} {W / 2 + 0.0001:.5f} {L / 2 + 0.0001:.5f}" pos="{T / 4:.4f} 0 0"
            rgba="0.2 0.5 0.3 1" contype="0" conaffinity="0" mass="0"/>
    </body>""")
    zone = []   # our area outline on the table (visual only): the stop line and the two diagonals
    w = cx - a.zone_x                                     # half-width of our area at the stop line
    for (x0, y0), (x1, y1) in (((a.edge_x, -half), (a.zone_x, -w)), ((a.edge_x, half), (a.zone_x, w)),
                               ((a.zone_x, -w), (a.zone_x, w))):
        c, ln = ((x0 + x1) / 2, (y0 + y1) / 2), np.hypot(x1 - x0, y1 - y0) / 2
        ang = np.arctan2(y1 - y0, x1 - x0)
        zone.append(f'<geom type="box" size="{ln:.4f} 0.0015 0.0002" pos="{c[0]:.4f} {c[1]:.4f} 0.0002" '
                    f'euler="0 0 {ang:.4f}" rgba="0.1 0.3 0.9 1" contype="0" conaffinity="0"/>')
    return f"""<mujoco model="hu">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/></visual>
  <worldbody>
    <light pos="0 0 1.2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="-0.6 0.4 0.8" dir="0.6 -0.4 -0.8" diffuse="0.4 0.4 0.4"/>
    <geom name="table" type="box" size="{half} {half} 0.015" pos="{cx:.4f} 0 -0.015" rgba="0.55 0.7 0.55 1"
          friction="{a.table_friction} 0.005 0.0001"/>
    {''.join(zone)}
    <camera name="overhead" pos="{a.hand_x - 0.05:.3f} 0 0.95" xyaxes="0 -1 0 1 0 0" fovy="40"/>
    <camera name="side" pos="{a.hand_x + 0.05:.3f} -0.42 0.16" xyaxes="1 0 0 0 0.35 1" fovy="55"/>
    {''.join(tiles)}
  </worldbody>
</mujoco>"""


def build(a, models, ys):
    spec = mujoco.MjSpec.from_string(scene_xml(a, ys))
    for side, model in models.items():
        arm = mujoco.MjSpec.from_file(str(ROOT / "assets/robots/robotstudio_so101/so101.xml"))
        frame = spec.worldbody.add_frame()
        frame.pos = model.base.tolist()
        spec.attach(arm, frame=frame, prefix=side + "_")
    m = spec.compile()
    m.opt.timestep = SIM_DT
    return m


# Planning ------------------------------------------------------------------------------------------------
class Planner:
    """Joint-goal paths for one arm with the VR-teleop IK and checks."""

    def __init__(self, side, model, a, speed):
        self.side, self.model, self.a = side, model, a
        self.lim = model.limits(margin=5)
        self.v = speed * SPEED_SHARE
        self.q = model.q(REST[side])
        self.issues = []

    def ik(self, tip, want_dir, roll):
        m, d, base, gid, qadr = self.model.m, self.model.d, self.model.base, self.model.gripper, self.model.qadr

        def res(x):
            d.qpos[:] = 0
            d.qpos[qadr] = np.r_[x, roll]
            mujoco.mj_kinematics(m, d)
            v = d.xmat[gid].reshape(3, 3) @ JAW_TIP
            return np.r_[(d.xpos[gid] + v + base - tip) * 100, (v / np.linalg.norm(v) - want_dir) * DIR_WEIGHT]
        lo, hi = self.lim[:4, 0], self.lim[:4, 1]
        best = None
        # warm start first (smooth paths); other starts only if it gets stuck
        for seed in (self.q[:4], (lo + hi) / 2, lo + (hi - lo) * [0.5, 0.7, 0.3, 0.5], lo + (hi - lo) * [0.5, 0.3, 0.7, 0.5]):
            with self.model._lock:
                x = solve_dls(res, np.clip(seed, lo, hi), lo, hi, iters=40)
            q = np.r_[x, roll]
            err = float(np.linalg.norm(self.model.tip(q) - tip))
            if best is None or err < best[1] - 1e-4:
                best = (q, err)
            if err < 0.002:
                break
        return best

    def front_extent(self, q):
        """How far (m) the gripper's collision shapes (housing, camera, both jaws) reach ahead of the jaw tip
        along +X, at pose q: where the descent has to start to come down clear of the tiles."""
        M, D, mdl = self.model.m, self.model.d, self.model
        with mdl._lock:
            tip = mdl.tip(q)
            mdl._fk(q)
            front = -1e9
            for g in range(M.ngeom):
                b = M.body(M.geom_bodyid[g]).name
                if b not in ("gripper", "moving_jaw_so101_v1", "camera_mount", "wrist") or not M.geom_contype[g]:
                    continue
                R = D.geom_xmat[g].reshape(3, 3)
                if M.geom_type[g] == 7:
                    k = M.geom_dataid[g]
                    v = M.mesh_vert[M.mesh_vertadr[k]:M.mesh_vertadr[k] + M.mesh_vertnum[k]]
                elif M.geom_type[g] == 6:
                    sz = M.geom_size[g]
                    v = np.array([[x, y, z] for x in (-sz[0], sz[0]) for y in (-sz[1], sz[1]) for z in (-sz[2], sz[2])])
                else:
                    v = np.zeros((1, 3)) + M.geom_size[g][0] * np.array([[1, 0, 0]])
                w = (v @ R.T) + D.geom_xpos[g] + mdl.base
                low = w[w[:, 2] < self.a.push_z / 1000 + TILE[0]]       # only parts low enough to meet a tile
                if len(low):
                    front = max(front, float(low[:, 0].max()))
        return max(0.0, front - tip[0])

    def static_check(self, q, where, contact=False):
        lowest = self.model.lowest_body(q, include_jaws=True)
        if lowest < self.a.floor_mm / 1000 - 1e-4:
            return f"{where}: gripper {lowest * 1000:.1f} mm above the table (min {self.a.floor_mm:.0f})"
        pts = bodies(self.model, q)
        low = pts[pts[:, 2] < ZONE_HEIGHT]
        bad = low[(low[:, 0] - self.a.cx > -np.abs(low[:, 1]) + 1e-9) | (low[:, 0] > self.a.zone_x)]
        if len(bad):
            return f"{where}: arm {len(bad)} point(s) below {ZONE_HEIGHT * 1000:.0f} mm outside our area"
        L, W, T = TILE
        a = self.a
        over = pts[(pts[:, 0] > a.hand_x - T / 2 - LINK_RADIUS) & (pts[:, 0] < a.hand_x + T / 2 + LINK_RADIUS)
                   & (np.abs(pts[:, 1]) < a.row_half + LINK_RADIUS)]
        tip = self.model.tip(q)
        links = over[np.linalg.norm(over - tip, axis=1) > TIP_ZONE]   # the slim jaws are checked on their own below
        low = links[links[:, 2] - LINK_RADIUS < L + TILE_CLEAR]
        if len(low):
            return f"{where}: arm passes {(L + TILE_CLEAR - (low[:, 2] - LINK_RADIUS).min()) * 1000:.0f} mm too low over the standing tiles"
        if not contact and abs(tip[1]) < a.row_half + 0.01 and abs(tip[0] - a.hand_x) < T / 2 + 0.01 \
                and self.model.lowest_body(q, include_jaws=True) < L + TILE_CLEAR:
            return f"{where}: jaws too low over the standing tiles"
        return None

    def joint_move(self, q_to, label, n=40):
        """Joint goals (raw) interpolated in joint space from the current q to q_to, each checked."""
        q_from = self.q.copy()
        out = []
        for k in range(1, n + 1):
            q = q_from + (q_to - q_from) * k / n
            why = self.static_check(q, label)
            if why:
                self.issues.append(why)
            out.append((np.rint(self.model.zero + self.model.sign * q * CPR), label))
        self.q = q_to.copy()
        return out

    def line(self, p0, p1, want_dir, roll, label, contact=False, roll_to=None):
        """Joint goals (raw counts) along the straight tip line p0 -> p1 (wrist roll turning from roll to
        roll_to on the way, if given), each checked."""
        roll_to = roll if roll_to is None else roll_to
        n = max(1, int(np.ceil(max(np.linalg.norm(np.subtract(p1, p0)) / PATH_STEP, abs(roll_to - roll) / 0.02))))
        out = []
        for k in range(1, n + 1):
            tip = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * k / n
            q, err = self.ik(tip, want_dir, roll + (roll_to - roll) * k / n)
            if err > 0.004:
                self.issues.append(f"{label}: {err * 1000:.0f} mm short of the planned tip point")
            why = self.static_check(q, label, contact)
            if why:
                self.issues.append(why)
            self.q = q
            out.append((np.rint(self.model.zero + self.model.sign * q * CPR), label))
        return out


def plan_arm(pl, a, groups, grip_raw):
    """The whole push sequence for one arm: list of (raw goals, gripper raw) per path point, and push markers."""
    L, W, T = TILE
    th = np.deg2rad(a.tilt_deg)                   # fingers lean toward the tiles: the jaw tip leads the push
    down = np.array([np.sin(th), 0.0, -np.cos(th)])
    x_back = a.hand_x - T / 2
    z = a.push_z / 1000
    yaw = 0.0 if a.strategy == "open" else 90.0     # jaw span along the row ("open") or across it ("closed")
    rest_q = pl.q.copy()
    setups = []
    for y in groups:
        # per group: the roll that keeps the jaws square to the row at this pan angle, and how far the
        # gripper's low parts reach ahead of the tip there (each descent starts clear of the tiles)
        q_a, _ = pl.ik(np.array([x_back - 0.04, y, z]), down, pl.q[4])
        roll, _ = pl.model.roll_for_yaw(q_a, yaw)
        q_low, _ = pl.ik(np.array([x_back - 0.04, y, z]), down, roll)
        lead = pl.front_extent(q_low)
        setups.append((y, roll, lead, x_back - lead - a.behind_mm / 1000))
    pl.lead_mm = [round(s_[2] * 1000, 1) for s_ in setups]
    pl.q = rest_q
    path = []
    y, roll, lead, x0 = setups[0]
    q_first, err = pl.ik(np.array([x0, y, ABOVE_Z]), down, roll)
    pl.q = rest_q
    if err > 0.004:
        pl.issues.append(f"approach: first point {err * 1000:.0f} mm out of reach")
    path += pl.joint_move(q_first, "approach")
    prev = None
    for gi, (y, roll, lead, x0) in enumerate(setups):
        above = np.array([x0, y, ABOVE_Z])
        if prev is not None:
            path += pl.line(prev[0], above, down, prev[1], f"group {gi} travel", roll_to=roll)
        low = np.array([x0, y, z])
        pushed = np.array([x_back - lead + a.push_mm / 1000, y, z])   # the gripper front goes push-mm past the back face
        path += pl.line(above, low, down, roll, f"group {gi} down", contact=True)
        path += pl.line(low, pushed, down, roll, f"group {gi} push", contact=True)
        path += pl.line(pushed, np.array([pushed[0], y, ABOVE_Z]), down, roll, f"group {gi} up", contact=True)
        path += pl.line(np.array([pushed[0], y, ABOVE_Z]), above, down, roll, f"group {gi} back")
        prev = (above, roll)
    path += pl.joint_move(pl.model.q(REST[pl.side]), "home")
    return [(p, grip_raw, lab) for p, lab in path]


# Simulation ----------------------------------------------------------------------------------------------
def tile_state(m, d, i):
    b = m.body(f"tile{i}").id
    R = d.xmat[b].reshape(3, 3)
    return d.xpos[b].copy(), R


def evaluate(m, d, a, ys):
    L, W, T = TILE
    out = []
    for i, y in enumerate(ys):
        p, R = tile_state(m, d, i)
        face_up = float(-R[:, 0] @ [0, 0, 1])          # the face points along the tile's local -X
        corners = np.array([p + R @ np.array([sx * T / 2, sy * W / 2, sz * L / 2])
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        in_zone = bool(np.all(corners[:, 0] - a.cx <= -np.abs(corners[:, 1]) - 1e-9) and np.all(corners[:, 0] <= a.zone_x))
        out.append({"tile": i, "face_up": round(face_up, 3), "ok_face_up": face_up > 0.9, "lying": bool(p[2] < T / 2 + 0.004),
                    "moved_mm": [round((p[0] - a.hand_x) * 1000, 1), round((p[1] - y) * 1000, 1)],
                    "in_our_area": in_zone, "front_edge_x_mm": round(float(corners[:, 0].max()) * 1000, 1)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", type=int, default=14)
    ap.add_argument("--hand-x", type=float, default=-0.13, help="tile centres' x (m); the arm bases are at x = -0.253")
    ap.add_argument("--gap", type=float, default=0.001, help="gap between tiles (m)")
    ap.add_argument("--table", type=float, default=0.85, help="square table side (m)")
    ap.add_argument("--edge-x", type=float, default=-0.29, help="x of the table edge on our side (m)")
    ap.add_argument("--zone-x", type=float, default=None, help="our stop line (m); default: hand row + 60 mm")
    ap.add_argument("--scan", action="store_true", help="only plan: report reach / area problems for a range of --hand-x")
    ap.add_argument("--strategy", choices=("closed", "open"), default="closed")
    ap.add_argument("--group", type=int, default=2, help="tiles per push with --strategy open")
    ap.add_argument("--left-tiles", type=int, default=None, help="tiles the left arm pushes (from our left end); "
                    "the right arm pushes the rest (default: half each; 0 or --tiles = one arm only)")
    ap.add_argument("--push-z", type=float, default=26.0, help="jaw tip height while pushing (mm); the tile is 30 mm tall")
    ap.add_argument("--tilt-deg", type=float, default=25.0, help="fingers lean this far from vertical toward the tiles")
    ap.add_argument("--push-mm", type=float, default=22.0, help="how far past the tiles' back face the gripper front pushes (mm)")
    ap.add_argument("--behind-mm", type=float, default=4.0,
                    help="clearance (mm) between the gripper's front and the tiles' back faces when it comes down")
    ap.add_argument("--floor-mm", type=float, default=20.0)
    ap.add_argument("--gap-mm", type=float, default=80.0)
    ap.add_argument("--tile-friction", type=float, default=0.4)
    ap.add_argument("--table-friction", type=float, default=0.4)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    a.cx = a.edge_x + a.table / 2
    if a.zone_x is None:
        a.zone_x = a.hand_x + 0.06
    L, W, T = TILE
    pitch = W + a.gap
    ys = [(i - (a.tiles - 1) / 2) * pitch for i in range(a.tiles)][::-1]      # tile 0 = our left end (+Y)
    a.row_half = max(abs(y) for y in ys) + W / 2
    models = {s: RealArmModel(arm=s) for s in ("left", "right")}
    speed = {s: json.loads((WS / ("configs/motion.json" if s == "left" else "configs/right/motion.json")).read_text())
             ["streaming"]["fast"]["max_speed_raw_per_s"] for s in models}

    # groups: left arm takes the +Y half (outer end first), right arm the -Y half
    half = a.tiles // 2 if a.left_tiles is None else a.left_tiles
    per = a.group if a.strategy == "open" else 1
    def centres(idx):
        return [float(np.mean([ys[j] for j in idx[k:k + per]])) for k in range(0, len(idx), per)]
    plans, planners = {}, {}
    # left: outer end -> middle; right: middle -> outer end (the arms move apart, never toward each other)
    for side, idx in (("left", list(range(0, half))), ("right", list(range(half, a.tiles)))):
        if not idx:
            plans[side] = []      # this arm stays at rest
            continue
        pl = Planner(side, models[side], a, speed[side])
        g = GRIP[side][1] if a.strategy == "open" else GRIP[side][0]
        plans[side] = plan_arm(pl, a, centres(idx), g)
        planners[side] = pl
    issues = {s: sorted(set(p.issues)) for s, p in planners.items()}
    if a.scan:
        return issues
    out = ROOT / "outputs/hu_sim" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    for s, iss in issues.items():
        for x in iss[:8]:
            print(f"  {s} plan: {x}")

    m = build(a, models, ys)
    d = mujoco.MjData(m)
    jid = {s: [m.joint(f"{s}_{n}").qposadr[0] for n in list(ARM) + ["gripper"]] for s in models}
    act = {s: [m.actuator(f"{s}_{n}").id for n in list(ARM) + ["gripper"]] for s in models}

    def set_arm(side, raw, g_raw, qpos=False):
        q = models[side].q(raw)
        gq = (g_raw - GRIPPER_RAW_ZERO) / CPR
        for k, adr in enumerate(jid[side][:5]):
            d.ctrl[act[side][k]] = q[k]
            if qpos:
                d.qpos[adr] = q[k]
        d.ctrl[act[side][5]] = gq
        if qpos:
            d.qpos[jid[side][5]] = gq

    cur = {s: np.array([REST[s][n] for n in ARM], float) for s in models}
    for s in models:
        set_arm(s, cur[s], plans[s][0][1] if plans[s] else GRIP[s][0], qpos=True)
    mujoco.mj_forward(m, d)
    renderer = mujoco.Renderer(m, 480, 640)
    table_gid = m.geom("table").id
    frames = []

    def snap(name=None):
        imgs = []
        for cam in ("overhead", "side"):
            renderer.update_scene(d, camera=cam)
            imgs.append(renderer.render())
        img = np.concatenate(imgs, axis=1)
        if name:
            import cv2
            cv2.imwrite(str(out / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return img

    for _ in range(int(0.5 / SIM_DT)):          # let the tiles settle
        mujoco.mj_step(m, d)
    snap("before.png")
    idx = {s: 0 for s in models}
    holds, t, min_gap, max_table_force = [], 0.0, 1e9, 0.0
    tile_gid = {m.geom(f"tile{i}").id: i for i in range(a.tiles)}
    first_touch = {}
    steps_per_ctrl = int(round(CTRL_DT / SIM_DT))
    while any(idx[s] < len(plans[s]) for s in models) and t < 120:
        for s in models:
            o = "right" if s == "left" else "left"
            if idx[s] >= len(plans[s]):
                continue
            # take as many path points as fit in this tick's joint step
            j, nxt = idx[s], cur[s]
            while j < len(plans[s]) and np.abs(plans[s][j][0] - cur[s]).max() <= planners[s].v * CTRL_DT:
                nxt, j = plans[s][j][0], j + 1
            if j == idx[s]:                     # one point further than a step: move part way toward it
                dlt = plans[s][j][0] - cur[s]
                nxt = cur[s] + dlt * planners[s].v * CTRL_DT / np.abs(dlt).max()
            gap = float(np.linalg.norm(bodies(models[s], models[s].q(nxt))[:, None]
                                       - bodies(models[o], models[o].q(cur[o]))[None], axis=2).min())
            min_gap = min(min_gap, gap)
            if gap < a.gap_mm / 1000:
                holds.append({"t": round(t, 2), "arm": s, "why": f"{gap * 1000:.0f} mm from the other arm"})
                continue                        # wait (as VR teleop does)
            cur[s], idx[s] = nxt, j
            set_arm(s, cur[s], plans[s][min(j, len(plans[s]) - 1)][1])
        for _ in range(steps_per_ctrl):
            mujoco.mj_step(m, d)
        for ci in range(d.ncon):                # any arm geom touching the table; first arm touch of each tile
            c = d.contact[ci]
            g1, g2 = c.geom1, c.geom2
            for tg, og in ((g1, g2), (g2, g1)):
                if tg in tile_gid and tile_gid[tg] not in first_touch:
                    bn = m.body(m.geom_bodyid[og]).name
                    if bn.startswith(("left_", "right_")):
                        side = bn.split("_")[0]
                        k = min(idx[side], len(plans[side]) - 1)
                        first_touch[tile_gid[tg]] = {"t": round(t, 2), "by": bn, "geom": m.geom(og).name,
                                                     "during": plans[side][k][2] if plans[side] else None}
            if table_gid not in (g1, g2):
                continue
            other = g2 if g1 == table_gid else g1
            if m.body(m.geom_bodyid[other]).name.startswith(("left_", "right_")):
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, ci, f)
                max_table_force = max(max_table_force, float(abs(f[0])))
        t += CTRL_DT
        if a.video:
            frames.append(snap())
    for _ in range(int(1.5 / SIM_DT)):          # let everything come to rest
        mujoco.mj_step(m, d)
    snap("after.png")
    tiles = evaluate(m, d, a, ys)
    ok = [x for x in tiles if x["ok_face_up"] and x["lying"] and x["in_our_area"]]
    summary = {"tiles": a.tiles, "face_up_lying_in_area": len(ok), "success": len(ok) == a.tiles,
               "plan_issues": issues, "gripper_lead_mm": {s: getattr(p, "lead_mm", None) for s, p in planners.items()}, "arm_waits": len(holds), "closest_arms_mm": round(min_gap * 1000),
               "arm_table_force_max_n": round(max_table_force, 3), "sim_time_s": round(t, 1),
               "settings": vars(a), "tile_size_m": TILE, "tile_results": tiles, "first_arm_touch": {str(k): v for k, v in sorted(first_touch.items())},
               "holds": holds[:50]}
    (out / "result.json").write_text(json.dumps(summary, indent=1) + "\n")
    if a.video and frames:
        import cv2
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out / "hu.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    renderer.close()
    bad = [x["tile"] for x in tiles if x not in ok]
    print(f"{len(ok)}/{a.tiles} tiles face up, lying, inside our area"
          + (f" (not: {bad})" if bad else "") + f"; closest arms {min_gap * 1000:.0f} mm; arm waits {len(holds)}; "
          f"{t:.1f} s of motion")
    for x in tiles:
        if x not in ok:
            print(f"   tile {x['tile']}: face_up {x['face_up']}, lying {x['lying']}, moved {x['moved_mm']} mm, "
                  f"in our area {x['in_our_area']}; first touched: {first_touch.get(x['tile'])}")
    print(f"Output: {out}")


def scan():
    """Plan only, for a range of hand-row positions: which ones the arms can push within the checks."""
    base = [x for x in sys.argv[1:] if x != "--scan"]
    for hx in np.arange(-0.20, -0.049, 0.01):
        sys.argv = [sys.argv[0], *base, "--scan", "--hand-x", f"{hx:.3f}"]
        iss = main()
        n = {s: len(iss.get(s, [])) for s in ("left", "right")}
        first = next((v[0] for v in iss.values() if v), "")
        print(f"hand_x {hx * 1000:6.0f} mm ({(hx + 0.253) * 1000:4.0f} mm in front of the bases): "
              f"problems left {n['left']:3d} right {n['right']:3d}  {first[:90]}", flush=True)


if __name__ == "__main__":
    scan() if "--scan" in sys.argv else main()
