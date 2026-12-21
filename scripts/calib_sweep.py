"""Automatic wrist camera calibration sweep for one SO-101 arm (2026-12-15).

The arm visits a planned set of observation poses above the printed table sheet and takes one wrist frame
at each, paired with the encoder reading it was taken at. scripts/calib_fit.py then fits the arm model
(base, joint zeros, camera mount) to all frames at once.

Planning (no motion): plan_poses() samples joint configurations inside the reviewed ranges and keeps those
whose wrist camera looks down at the sheet from a safe height, so shoulder, elbow, wrist tilt and roll all
vary. A spread out subset is chosen: training poses, independent validation poses (never fitted; half of
them over the arm's own wall slots) and repeats of some training poses approached from another pose
(repeatability). scripts/calib_plan_check.py validates the plan in the simulator before any real motion.

Motion: CalibSweep is a grasp_tile.Grasp, so it uses the same move splitting, path checks, temperature
checks, STOP handling and return to rest. It never closes the gripper on anything and never descends.
"""

import hashlib
import json
import time

import numpy as np

from scripts import grasp_tile as gt

ARM = gt.ARM
PLAN_VERSION = 1
MIN_BODY_MM = 75.0       # wrist, gripper and camera stay this far above the table at every pose
MIN_LINK_MM = 60.0       # every link
MIN_PATH_TIP_MM = 70.0   # jaw tip along every leg between poses
MAX_TILT_DEG = 55.0      # camera axis from straight down
CAM_HEIGHT_MM = (100.0, 300.0)
LOOK_HALF_MM = 230.0     # the camera looks at a point on the sheet
BASE_KEEPOUT_MM = 130.0  # ... not under an arm base
SETTLE_READS = 2         # positions reads that must agree before a frame is taken
SETTLE_AGREE_RAW = 2


def look_at(model, q):
    """Where the camera axis meets the table (mm), camera height (mm) and tilt from straight down (deg)."""
    R, p = model.camera(q)
    z = R[:, 2]
    if z[2] >= -1e-3:
        return None
    s = -p[2] / z[2]
    P = p + s * z
    tilt = float(np.degrees(np.arccos(np.clip(-z[2], -1, 1))))
    return P[:2] * 1000, float(p[2] * 1000), tilt


MARKER_MIN_SIDE_PX = 110  # the marker must look at least this big (corner accuracy)
MARKER_EDGE_PX = 25


def marker_view(model, q):
    """Marker side in px if all four ArUco corners are well inside the wrist image and off the jaws, else None."""
    import cv2
    h = 48.0 / 1000
    corners = np.array([[h, h, 0], [h, -h, 0], [-h, -h, 0], [-h, h, 0]])
    R, p = model.camera(q)
    if np.any((corners - p) @ R[:, 2] <= 0.02):
        return None
    uv = model.project(q, corners)
    W, H = 1280, 720
    if uv.min() < MARKER_EDGE_PX or uv[:, 0].max() > W - MARKER_EDGE_PX or uv[:, 1].max() > H - MARKER_EDGE_PX:
        return None
    mask = getattr(model, "finger_mask", None)
    if mask is not None and any(cv2.pointPolygonTest(np.asarray(mask, np.float32), (float(u), float(v)), True) > -15
                                for u, v in uv):
        return None
    side = float(np.mean([np.linalg.norm(uv[i] - uv[(i + 1) % 4]) for i in range(4)]))
    return side if side >= MARKER_MIN_SIDE_PX else None


def candidate(model, raw, bases_mm, need_marker=False):
    q = model.q(raw)
    if model.lowest_body(q, include_jaws=True) * 1000 < MIN_BODY_MM or model.lowest_link(q) * 1000 < MIN_LINK_MM \
            or model.tip(q)[2] * 1000 < MIN_BODY_MM:
        return None
    la = look_at(model, q)
    if la is None:
        return None
    P, h, tilt = la
    if tilt > MAX_TILT_DEG or not CAM_HEIGHT_MM[0] <= h <= CAM_HEIGHT_MM[1] or np.max(np.abs(P)) > LOOK_HALF_MM:
        return None
    if min(np.linalg.norm(P - b) for b in bases_mm) < BASE_KEEPOUT_MM:
        return None
    side = marker_view(model, q)
    if need_marker and side is None:
        return None
    return dict(raw={j: int(raw[j]) for j in ARM}, look_at_mm=P.round(1).tolist(), cam_height_mm=round(h, 1),
                tilt_deg=round(tilt, 1), marker_px=None if side is None else round(side))


def farthest(points, k, start=None, taken=()):
    """Indices of k points chosen by farthest point sampling (features already scaled)."""
    pts = np.asarray(points, float)
    chosen = list(taken)
    d = np.full(len(pts), np.inf)
    for c in chosen:
        d = np.minimum(d, np.linalg.norm(pts - pts[c], axis=1))
    if not chosen:
        chosen.append(int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1))) if start is None else start)
        d = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    while len(chosen) < len(taken) + k and np.isfinite(d).any() and d.max() > 0:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return chosen[len(taken):]


MARKER_VIEW_MM = 45.0    # look-at this close to the sheet centre: the ArUco marker is in view (unambiguous anchor)


def plan_marker_poses(model, arm, *, n_train=25, n_val=10, n_repeat=5, samples=60000, seed=0, bases_mm=()):
    """2026-12-15 (real right sweep 20261215-232207): the printed sheet was ambiguous from high tilted views and
    only 11 of 38 frames saw the ArUco marker. Every pose here sees the whole marker (unambiguous corners), from
    configurations spread over the joint ranges (what identifies the joint zeros). Validation poses are the
    joint-space extremes held out from the fit."""
    rng = np.random.default_rng(seed)
    lim = model.limits()
    lo = np.array([model.raw(np.r_[lim[:, 0]])[j] for j in ARM])
    hi = np.array([model.raw(np.r_[lim[:, 1]])[j] for j in ARM])
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    cands = []
    for _ in range(samples):
        c = candidate(model, dict(zip(ARM, rng.integers(lo, hi + 1))), bases_mm, need_marker=True)
        if c:
            cands.append(c)
    if len(cands) < n_train + n_val:
        raise ValueError(f"only {len(cands)} safe poses that see the marker in {samples} samples")
    span = np.maximum(hi - lo, 1)
    feat = np.array([[(c["raw"][j] - lo[i]) / span[i] * 4 for i, j in enumerate(ARM)] +
                     [c["cam_height_mm"] / 40.0, c["tilt_deg"] / 12.0] for c in cands])
    val = farthest(feat, n_val)
    rest = [i for i in range(len(cands)) if i not in val]
    train = [rest[i] for i in farthest(feat[rest], n_train)]
    poses = [dict(cands[i], role="train") for i in train] + [dict(cands[i], role="validation") for i in val]
    return order_and_repeat(poses, n_repeat)


LOW_TIP_MM = (30.0, 75.0)     # low poses: jaw tips this high (grip-like configurations)
LOW_FREE_MM = 40.0            # ... and jaws, gripper and camera at least this far (xy) from any wall or rack cell


def rect_dist(p, c):
    d = np.abs(np.asarray(p, float) - c["xy"]) - [c["depth"] / 2, c["width"] / 2]
    return float(np.hypot(*np.maximum(d, 0)))


def low_candidate(model, raw, hard_cells, bases_mm):
    """A grip-height pose over tile-free sheet: jaws LOW_TIP_MM above the table, low parts clear of walls/racks."""
    q = model.q(raw)
    tip = model.tip(q) * 1000
    if not LOW_TIP_MM[0] <= tip[2] <= LOW_TIP_MM[1]:
        return None
    if model.lowest_body(q, include_jaws=True) * 1000 < LOW_TIP_MM[0] - 5 or model.lowest_link(q) * 1000 < MIN_LINK_MM:
        return None
    gp, _ = model.gripper_pose(q)
    _, cam = model.camera(q)
    for p in (tip[:2], gp[:2] * 1000, cam[:2] * 1000):
        if np.max(np.abs(p)) > 240 or min(rect_dist(p, c) for c in hard_cells) < LOW_FREE_MM:
            return None
        if min(np.linalg.norm(p - b) for b in bases_mm) < BASE_KEEPOUT_MM:
            return None
    la = look_at(model, q)
    if la is None or la[2] > MAX_TILT_DEG:
        return None
    return dict(raw={j: int(raw[j]) for j in ARM}, look_at_mm=la[0].round(1).tolist(), cam_height_mm=round(la[1], 1),
                tilt_deg=round(la[2], 1), tip_mm=tip.round(1).tolist(), marker_px=None, low=True)


RACK_FREE_MM = 60.0           # 2026-12-16: the real right sweep's low poses behind the hand rack needed tiles moved
LEG_LOW_MM, LEG_FREE_MM = 90.0, 45.0   # below this jaw height a leg stays this far from any wall or rack cell


def leg_clear(model, raw_a, raw_b, hard_cells):
    """The straight joint leg never carries low jaws, gripper or camera near a wall or rack."""
    qa, qb = model.q(raw_a), model.q(raw_b)
    for s in np.linspace(0, 1, 41):
        q = qa + s * (qb - qa)
        if min(model.lowest_body(q, include_jaws=True), model.tip(q)[2]) * 1000 > LEG_LOW_MM:
            continue
        for p in (model.tip(q)[:2], model.gripper_pose(q)[0][:2]):
            if min(rect_dist(p * 1000, c) for c in hard_cells) < (LEG_FREE_MM if s < 1 else LOW_FREE_MM):
                return False
    return True


def plan_lowmix_poses(model, arm, *, hard_cells, bases_mm, n_high=(26, 10), n_low=(14, 6), n_repeat=4,
                      samples=300000, seed=0, rack_cells=(), hover_raw=None):
    """2026-12-16 (real right fit: the high-only sweep left grip height unconstrained; the best camera model put
    the jaws 12 mm off at a real grip). One sweep: high marker views (unambiguous corners) + grip-height poses
    over tile-free sheet, each split into train / held-out validation, plus repeats."""
    rng = np.random.default_rng(seed)
    lim = model.limits()
    lo = np.array([model.raw(np.r_[lim[:, 0]])[j] for j in ARM])
    hi = np.array([model.raw(np.r_[lim[:, 1]])[j] for j in ARM])
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    span = np.maximum(hi - lo, 1)
    high, low = [], []
    for _ in range(samples):
        raw = dict(zip(ARM, rng.integers(lo, hi + 1)))
        c = candidate(model, raw, bases_mm, need_marker=True)
        if c:
            high.append(c)
            continue
        c = low_candidate(model, raw, hard_cells, bases_mm)
        if c and rack_cells:
            # in front of the hand rack only (table side), never behind it
            front = max(k["xy"][0] + k["depth"] / 2 for k in rack_cells) + RACK_FREE_MM
            gp = model.gripper_pose(model.q(raw))[0][0] * 1000
            if min(c["tip_mm"][0], gp) < front:
                c = None
        if c and hover_raw is not None and not leg_clear(model, hover_raw, raw, hard_cells):
            c = None
        if c:
            low.append(c)
    if len(high) < sum(n_high) or len(low) < sum(n_low):
        raise ValueError(f"not enough poses: {len(high)} high marker views, {len(low)} low poses")

    def pick(cands, n_tr, n_va, extra):
        feat = np.array([[(c["raw"][j] - lo[i]) / span[i] * 4 for i, j in enumerate(ARM)] + extra(c) for c in cands])
        va = farthest(feat, n_va)
        rest = [i for i in range(len(cands)) if i not in va]
        tr = [rest[i] for i in farthest(feat[rest], n_tr)]
        return [dict(cands[i], role="train") for i in tr] + [dict(cands[i], role="validation") for i in va]

    poses = pick(high, *n_high, lambda c: [c["cam_height_mm"] / 40.0]) + \
        pick(low, *n_low, lambda c: [c["tip_mm"][0] / 50.0, c["tip_mm"][1] / 50.0, c["tip_mm"][2] / 15.0])
    return order_and_repeat(poses, n_repeat)


def order_and_repeat(poses, n_repeat):
    order, left = [], list(range(len(poses)))
    cur = np.array([poses[0]["raw"][j] for j in ARM], float)
    while left:
        k = min(left, key=lambda i: np.abs(np.array([poses[i]["raw"][j] for j in ARM]) - cur).max())
        order.append(k)
        left.remove(k)
        cur = np.array([poses[k]["raw"][j] for j in ARM], float)
    poses = [poses[i] for i in order]
    tr = [i for i, p in enumerate(poses) if p["role"] == "train"]
    for i in tr[:: max(1, len(tr) // n_repeat)][:n_repeat][::-1]:
        poses.append(dict(poses[i], role="repeat", repeat_of=i))
    for i, p in enumerate(poses):
        p["index"] = i
    return poses


def plan_poses(model, arm, *, n_train=25, n_val=8, n_repeat=5, samples=6000, seed=0, wall_xy_mm=(), bases_mm=(),
               n_marker_train=6, n_marker_val=3):
    """Reviewed-range joint samples -> train / validation / repeat observation poses, ordered for travel."""
    rng = np.random.default_rng(seed)
    lim = model.limits()
    lo, hi = (np.array([model.raw(np.r_[lim[:, 0]])[j] for j in ARM]), np.array([model.raw(np.r_[lim[:, 1]])[j] for j in ARM]))
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    cands = []
    for _ in range(samples):
        raw = dict(zip(ARM, rng.integers(lo, hi + 1)))
        c = candidate(model, raw, bases_mm)
        if c:
            cands.append(c)
    if len(cands) < n_train + n_val:
        raise ValueError(f"only {len(cands)} safe observation poses found in {samples} samples")
    feat = np.array([[*np.asarray(c["look_at_mm"]) / 60.0, c["cam_height_mm"] / 40.0, c["tilt_deg"] / 12.0,
                      c["raw"]["wrist_roll"] / 150.0, c["raw"]["elbow_flex"] / 250.0] for c in cands])
    # validation first: spread over the sheet, half of it over this arm's wall slots (where it grasps)
    look = np.array([c["look_at_mm"] for c in cands])
    val = []
    marker = [i for i, P in enumerate(look) if np.linalg.norm(P) < MARKER_VIEW_MM]
    if marker:   # validation the real arm can check without the print's 22 mm repeat
        val = [marker[i] for i in farthest(feat[marker], min(n_marker_val, len(marker)))]
    if len(wall_xy_mm):
        near = [i for i, P in enumerate(look) if min(np.linalg.norm(P - w) for w in wall_xy_mm) < 35]
        near = [i for i in near if i not in val]
        if near:
            val += [near[i] for i in farthest(feat[near][:, :3], min(n_val // 2, len(near)))]
    rest = [i for i in range(len(cands)) if i not in val]
    val += [rest[i] for i in farthest(look[rest] / 60.0, n_val - len(val))]
    rest = [i for i in range(len(cands)) if i not in val]
    mk = [i for i in rest if i in marker]
    train = [mk[i] for i in farthest(feat[mk], min(n_marker_train, len(mk)))] if mk else []
    rest = [i for i in rest if i not in train]
    pick = farthest(feat[rest], n_train - len(train), taken=())
    train += [rest[i] for i in pick]
    poses = [dict(cands[i], role="train") for i in train] + [dict(cands[i], role="validation") for i in val]
    # order: greedy nearest neighbour in joint space from the hover pose
    order, left = [], list(range(len(poses)))
    cur = np.array([poses[0]["raw"][j] for j in ARM], float)
    while left:
        k = min(left, key=lambda i: np.abs(np.array([poses[i]["raw"][j] for j in ARM]) - cur).max())
        order.append(k)
        left.remove(k)
        cur = np.array([poses[k]["raw"][j] for j in ARM], float)
    poses = [poses[i] for i in order]
    # repeats: revisit some training poses at the end, so each is approached from a different pose
    tr = [i for i, p in enumerate(poses) if p["role"] == "train"]
    for i in tr[:: max(1, len(tr) // n_repeat)][:n_repeat][::-1]:
        poses.append(dict(poses[i], role="repeat", repeat_of=i))
    for i, p in enumerate(poses):
        p["index"] = i
    return poses


def plan_record(arm, poses, identity, notes):
    body = dict(version=PLAN_VERSION, arm=arm, calibration=identity, poses=poses, notes=notes)
    blob = json.dumps(body, sort_keys=True).encode()
    return dict(body, sha256=hashlib.sha256(blob).hexdigest())


def load_plan(path, model, survey_id=None):
    """The reviewed plan, refused if edited after review or made for another arm model."""
    rec = json.loads(open(path).read())
    body = {k: v for k, v in rec.items() if k not in ("sha256", "review")}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != rec["sha256"]:
        raise ValueError("calibration plan was changed after it was made: make and review it again")
    if (rec.get("review") or {}).get("ok") is not True:
        raise ValueError("calibration plan has not passed the simulator check (scripts/calib_plan_check.py)")
    now = gt.calibration_identity(model, survey_id)
    if rec["calibration"]["joint_map"] != now["joint_map"] or rec["arm"] != model.arm:
        raise ValueError("calibration plan was made for another arm model: make and review it again")
    return rec


def check_start_at(poses, start_at):
    """A sweep may resume only at a low pose: that leg always runs hover_test -> pose, which is exactly the leg
    the simulator review checked. Starting at a high pose would be a new, unreviewed leg."""
    if start_at == 0:
        return
    if not 0 < start_at < len(poses):
        raise ValueError(f"start pose {start_at} is outside the plan (0 to {len(poses) - 1})")
    if not poses[start_at].get("low"):
        ok = [i for i, p in enumerate(poses) if p.get("low")]
        raise ValueError(f"cannot resume at pose {start_at}: only at a low pose ({ok})")


class CalibSweep(gt.Grasp):
    """Visit the plan's poses and record paired wrist frames. One start confirmation, then automatic; SPACE /
    STOP still stops at once, and any refusal (range, path, temperature, tracking) stops the sweep."""

    def __init__(self, args, model, feeds, plan):
        super().__init__(args, model, None, feeds)
        self.plan_rec = plan
        self.layout = None
        self.selected = None

    def sequence(self):
        poses = self.plan_rec["poses"]
        start_at = int(getattr(self.a, "start_at", 0) or 0)
        check_start_at(poses, start_at)
        self.log({"calib_plan": dict(sha256=self.plan_rec["sha256"], poses=len(poses), arm=self.arm, start_at=start_at)})
        self.gate(f"Calibration sweep, {self.arm} arm: {len(poses) - start_at} observation poses, jaws at least "
                  f"{LOW_TIP_MM[0] if any(p.get('low') for p in poses) else MIN_BODY_MM:.0f} mm above the table, no grasping. The other arm must be at rest. "
                  "Press c to switch torque on and start (SPACE stops at any time).")
        self.calibration = gt.calibration_identity(self.model, getattr(self, "survey_id", None))
        self.log({"calibration": self.calibration})
        self.client = gt.ArmClient(self.log, self.arm)
        if not self.client.hello.get("ok"):
            raise gt.Halt(f"motor server refused: {self.client.hello}")
        start = self.client.hello["pos"]
        self.q = self.model.q(start)
        self.pos_raw = {j: int(start[j]) for j in ARM}
        hover = self.poses["hover_test"]["raw"]
        self.check_path(self.q, self.model.q(hover))   # before torque: refuse a bad start pose while still limp
        r = self.check(self.client.call("enable"), "torque on")
        self.torque_on = True
        self.rest = {j: r["pos"][j] for j in ARM}
        if r["pos"].get("gripper", self.jaws_touch) > self.jaws_touch + 30:
            self.say("Closing the gripper first (an open jaw hides the sheet)")
            self.gripper(self.client.hello["ranges"]["gripper"][0], "close gripper")
        self.say("Moving to hover_test")
        self.move(hover, "move to hover_test", settle=False)
        self.extended = True
        for k, p in enumerate(poses):
            if k < start_at:
                continue
            q_to = self.model.q(p["raw"])
            tip, link = self.model.path_minima(self.q, q_to)
            low_end = p.get("low") or self.model.tip(self.q)[2] * 1000 < MIN_BODY_MM
            if low_end or tip * 1000 < MIN_PATH_TIP_MM or link * 1000 < MIN_LINK_MM:
                self.say(f"pose {k}: direct leg too low (tip {tip * 1000:.0f} mm), going via hover_test")
                self.move(hover, "via hover_test", settle=False)
            self.say(f"Calibration pose {k + 1}/{len(poses)} ({p['role']}): camera looks at "
                     f"({p['look_at_mm'][0]:.0f}, {p['look_at_mm'][1]:.0f}) mm from {p['cam_height_mm']:.0f} mm")
            self.move(p["raw"], f"calibration pose {k}")
            self.wait_still()
            self.wrist_frame(f"cal{k:02d}_{p['role']}")
            self.log({"calib_pose": dict(index=k, role=p["role"], commanded=p["raw"], actual=dict(self.pos_raw),
                                         repeat_of=p.get("repeat_of"), low=bool(p.get("low")),
                                         frame_seq=self.frame_seq)})
            self.check_temps()
        self.say("Calibration sweep complete: returning to rest")
        self.completed = True
        self.go_home("calibration sweep complete")

    def wait_still(self):
        """Settled: SETTLE_READS consecutive position reads within SETTLE_AGREE_RAW counts."""
        prev = None
        for _ in range(15):
            time.sleep(0.15)
            r = self.check(self.client.call("positions"), "read positions")
            cur = np.array([r["pos"][j] for j in ARM], float)
            if prev is not None and np.abs(cur - prev).max() <= SETTLE_AGREE_RAW:
                return
            prev = cur
        raise gt.Halt("arm did not hold still for the calibration frame")
