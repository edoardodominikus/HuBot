"""Model of the real left SO-101 for planning: FK/IK, path checks and the wrist camera.

Built from the standalone SO-101 MJCF, configs/real_joint_map.yaml (joint zeros,
base position, fitted wrist-camera mount) and configs/wrist_camera.json (lens).
Raw joint values are LeRobot encoder counts; world is the table frame in metres
(+X away from the player, +Y to the player's left, +Z up) unless named _mm.
"""

import functools
import json
import os
import threading
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
CPR = 4096 / (2 * np.pi)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])
JAW_TIP = np.array([-0.0081, 0.0, -0.1018])  # fixed-jaw tip in the gripper body frame
RANGE_MARGIN = 30
GRIPPER_RAW_ZERO = 2053  # real_joint_map.yaml gripper raw_at_zero (jaws just closed)
# Image region covered by the jaws in the wrist camera (excluded from detection).
# Traced from the 2026-11-19 hover frame (closed jaws), padded by the detector's 9 px dilation.
FINGER_MASK_PX = np.array([[300, 720], [300, 650], [420, 640], [600, 452], [690, 452], [860, 610], [960, 650], [960, 720]], np.int32)
# 2026-12-15: the right wrist camera's jaws, fitted on grasp_runs/20261215-000211-dry hover frames (jaws closed).
# The left mask starts 45 px above the right jaw tips and hid the tile right under the jaws.
FINGER_MASK_PX_RIGHT = np.array([[360, 720], [360, 700], [628, 500], [714, 500], [930, 665], [960, 690], [960, 720]], np.int32)
FINGER_MASK_BY_ARM = {"left": FINGER_MASK_PX, "right": FINGER_MASK_PX_RIGHT}


def motion_settings(ws=None, motion_file="configs/motion.json"):
    """Joint ranges for planning: your own motion.json if present, else the committed left-arm reference.

    Only ranges and limits are read here. Motion approvals are enforced by hardware/scripts/arm_server.py,
    which always requires your own motion.json.
    """
    ws = Path(ws or WS)
    path = ws / motion_file
    candidates = [path] + [path.with_name(f"motion.{side}-validated.json") for side in ("left", "right")]
    for candidate in candidates:
        if candidate.exists():
            return json.loads(candidate.read_text())
    raise FileNotFoundError(f"No motion settings at {path}")


def _locked(fn):
    """MjData is scratch space: one thread at a time per model instance."""
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper


ARM_FILES = {  # per arm: joint map, wrist lens, motion profile (so101_workspace), table corrections
    "left": ("configs/real_joint_map.yaml", "configs/wrist_camera.json", "configs/motion.json", True),
    "right": ("configs/real_joint_map_right.yaml", "configs/wrist_camera_right.json", "configs/right/motion.json", False),
}


def calibrated_map(arm):
    """configs/real_joint_map[_right]_calibrated.yaml when it exists and was fitted on the servo calibration that
    is installed now; else None (the original map is used). A changed servo calibration (offsets, homing)
    invalidates it: re-run the calibration sweep."""
    import hashlib
    import sys
    p = ROOT / ARM_FILES[arm][0].replace(".yaml", "_calibrated.yaml")
    if not p.exists():
        return None
    try:
        cal = yaml.safe_load(p.read_text())
        servo = ROOT / cal["servo_calibration"]
        ok = hashlib.sha256(servo.read_bytes()).hexdigest() == cal["servo_calibration_sha256"]
    except (OSError, KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        print(f"WARNING: {p.name} was fitted on another servo calibration; using the original map. "
              "Re-run the calibration sweep.", file=sys.stderr, flush=True)
        return None
    return p


class RealArmModel:
    def __init__(self, map_path=None, lens=None, arm="left"):
        if arm not in ARM_FILES:
            raise ValueError(f"arm must be one of {list(ARM_FILES)}")
        self.arm = arm
        self.finger_mask = FINGER_MASK_BY_ARM[arm]
        map_default, lens_default, motion_file, corrections = ARM_FILES[arm]
        self.calibration_file = None
        if map_path is None:
            cal = calibrated_map(arm)
            if cal is not None:          # automatic calibration (scripts/calib_fit.py --install): a complete set
                map_path, corrections = cal, False
                self.calibration_file = str(cal)
        map_path = map_path or ROOT / map_default
        self.map_path = Path(map_path)
        lens = lens or ROOT / lens_default
        self._lock = threading.RLock()
        cfg = yaml.safe_load(Path(map_path).read_text())
        j = cfg["joints"]
        self.gripper_zero = j["gripper"]["raw_at_zero"]
        self.gripper_sign = j["gripper"]["sign"]
        self.sign = np.array([j[n]["sign"] for n in ARM], float)
        self.zero = np.array([j[n]["raw_at_zero"] for n in ARM], float)
        self.base = np.array(cfg["base_position_m"], float)
        corr = ROOT / "configs/real_arm_corrections.yaml"   # measured for the left arm only
        if corrections and corr.exists():
            self.base = self.base + np.array(yaml.safe_load(corr.read_text()).get("base_offset_m", [0, 0, 0]), float)
        mount = cfg["wrist_camera_mount"]
        self.mount_R = Rotation.from_rotvec(mount["rotation_correction_rotvec"]).as_matrix()
        self.mount_t = np.array(mount["translation_correction_m"], float)
        lens = json.loads(Path(lens).read_text())
        self.K = np.array(lens["camera_matrix"], float)
        self.dist = np.array(lens["distortion_coefficients"], float).ravel()
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robots/robotstudio_so101/so101.xml"))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(n).qposadr[0] for n in ARM]
        cam = self.m.camera("wrist_cam")
        self.cam_body = cam.bodyid[0]
        self.cam_pos = cam.pos.copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, cam.quat)
        self.cam_rot = R.reshape(3, 3)
        self.gripper = self.m.body("gripper").id
        self.jaw_joint = self.m.joint("gripper").id
        motion = motion_settings(motion_file=motion_file)
        self.ranges = {n: tuple(motion["validated_ranges_raw"][n]) for n in ARM}

    # Conversions -------------------------------------------------------------
    def q(self, raw):
        r = np.array([raw[n] for n in ARM] if isinstance(raw, dict) else raw, float)[:5]
        return self.sign * (r - self.zero) / CPR

    def raw(self, q, margin=RANGE_MARGIN):
        r = np.rint(self.zero + self.sign * np.asarray(q, float) * CPR).astype(int)
        out = {}
        for n, v in zip(ARM, r):
            lo, hi = self.ranges[n]
            if not lo + margin <= v <= hi - margin:
                raise ValueError(f"{n} {v} outside reviewed range [{lo}, {hi}] less {margin}")
            out[n] = int(v)
        return out

    def limits(self, margin=RANGE_MARGIN):
        lo = self.q([self.ranges[n][0] + margin for n in ARM])
        hi = self.q([self.ranges[n][1] - margin for n in ARM])
        return np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)])

    # Kinematics ----------------------------------------------------------------
    def _fk(self, q):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    @_locked
    def tip(self, q):
        self._fk(q)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        return self.d.xpos[self.gripper] + R @ JAW_TIP + self.base

    @_locked
    def finger_dir(self, q):
        self._fk(q)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        v = R @ JAW_TIP
        return v / np.linalg.norm(v)

    @_locked
    def closing_dir(self, q):
        """Horizontal unit vector along which the jaws close (sign irrelevant)."""
        self._fk(q)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        tip = self.d.xpos[self.gripper] + R @ JAW_TIP
        axis = self.d.xaxis[self.jaw_joint]
        v = np.cross(axis, tip - self.d.xanchor[self.jaw_joint])
        v[2] = 0
        return v / np.linalg.norm(v)

    @_locked
    def jaw_tips(self, q, grip_raw):
        """World positions (m) of the fixed and moving jaw tips with the gripper at grip_raw."""
        gid = self.m.joint("gripper").qposadr[0]
        mj = self.m.body("moving_jaw_so101_v1").id
        def at(qg):
            self.d.qpos[:] = 0
            self.d.qpos[self.qadr] = q
            self.d.qpos[gid] = qg
            mujoco.mj_kinematics(self.m, self.d)
            Rg = self.d.xmat[self.gripper].reshape(3, 3)
            return (self.d.xpos[self.gripper] + Rg @ JAW_TIP, self.d.xpos[mj].copy(), self.d.xmat[mj].reshape(3, 3).copy())
        f0, p0, R0 = at(0.0)
        local = R0.T @ (f0 - p0)  # at zero the tips meet, so this point rides on the moving jaw's tip
        f, p, R = at(self.gripper_sign * (grip_raw - self.gripper_zero) / CPR)
        return f + self.base, p + R @ local + self.base

    @_locked
    def lowest_link(self, q):
        self._fk(q)
        return min(self.d.xpos[i][2] for i in range(3, self.m.nbody)) + self.base[2]

    @_locked
    def lowest_body(self, q, include_jaws=False):
        """Lowest point (m, world) of the wrist, gripper housing and camera collision shapes (jaws optional)."""
        self._fk(q)
        M, D = self.m, self.d
        bodies = {"wrist", "gripper", "camera_mount"} | ({"moving_jaw_so101_v1"} if include_jaws else set())
        low = 1e9
        for g in range(M.ngeom):
            b = M.body(M.geom_bodyid[g]).name
            name = M.geom(g).name or ""
            if b not in bodies or M.geom_type[g] not in (6, 7) or not M.geom_contype[g]:
                continue
            if not include_jaws and name.startswith("fixed_jaw"):
                continue
            R = D.geom_xmat[g].reshape(3, 3)
            if M.geom_type[g] == 7:
                a = M.geom_dataid[g]
                v = M.mesh_vert[M.mesh_vertadr[a]:M.mesh_vertadr[a] + M.mesh_vertnum[a]]
            else:
                sz = M.geom_size[g]
                v = np.array([[x, y, z] for x in (-sz[0], sz[0]) for y in (-sz[1], sz[1]) for z in (-sz[2], sz[2])])
            low = min(low, float(((v @ R.T) + D.geom_xpos[g])[:, 2].min()))
        return low + self.base[2]

    @_locked
    def gripper_pose(self, q):
        self._fk(q)
        return self.d.xpos[self.gripper] + self.base, self.d.xmat[self.gripper].reshape(3, 3).copy()

    @_locked
    def ik(self, goal, roll_q, seed, down_weight=0.3):
        """Jaw tip at goal (m), fingers as close to straight down as reachable, wrist roll fixed."""
        lim = self.limits()[:4]
        full = lambda x: np.r_[x, roll_q]
        res = lambda x: np.r_[(self.tip(full(x)) - goal) * 100, (self.finger_dir(full(x)) - [0, 0, -1]) * down_weight]
        seeds = [np.asarray(seed, float)[:4], [0.3, -0.5, 0.8, 1.0], [0.2, 0.0, 0.5, 1.2]]
        best = min((least_squares(res, np.clip(s, lim[:, 0] + 1e-3, lim[:, 1] - 1e-3), bounds=(lim[:, 0], lim[:, 1]))
                    for s in seeds), key=lambda r: r.cost)
        q = full(best.x)
        err = np.linalg.norm(self.tip(q) - goal)
        tilt = float(np.degrees(np.arccos(np.clip(-self.finger_dir(q)[2], -1, 1))))
        return q, err, tilt

    @_locked
    def path_minima(self, qa, qb, n=41):
        s = np.linspace(0, 1, n)
        tip = min(self.tip(qa + t * (qb - qa))[2] for t in s)
        link = min(self.lowest_link(qa + t * (qb - qa)) for t in s)
        return tip, link

    @_locked
    def roll_for_yaw(self, q, tile_yaw_deg):
        """Wrist roll (rad) nearest the current one that closes the jaws across the tile's short side."""
        want = np.deg2rad(tile_yaw_deg + 90.0)  # closing direction along the tile's short axis
        lim = self.limits()[4]
        rolls = np.linspace(lim[0], lim[1], 721)
        # The roll joint turns the jaws rigidly about its own axis, so one pose gives the closing direction at every
        # roll (2026-12-16, same answers as the old loop over closing_dir: tests/test_roll_for_yaw.py).
        self._fk(np.r_[q[:4], rolls[0]])
        tip = self.d.xpos[self.gripper] + self.d.xmat[self.gripper].reshape(3, 3) @ JAW_TIP
        v = np.cross(self.d.xaxis[self.jaw_joint], tip - self.d.xanchor[self.jaw_joint])
        k = self.d.xaxis[self.m.joint("wrist_roll").id]
        turn = (rolls - rolls[0])[:, None]
        c = v * np.cos(turn) + np.cross(k, v) * np.sin(turn) + k * (k @ v) * (1 - np.cos(turn))
        diff = np.abs(((np.arctan2(c[:, 1], c[:, 0]) - want) + np.pi / 2) % np.pi - np.pi / 2)
        i = int(np.argmin(diff + 0.05 * np.abs(rolls - q[4])))
        return float(rolls[i]), float(np.degrees(diff[i]))

    # Wrist camera ----------------------------------------------------------------
    @_locked
    def camera(self, q):
        """OpenCV camera pose in world: rotation (columns = camera axes) and position."""
        self._fk(q)
        Rb = self.d.xmat[self.cam_body].reshape(3, 3)
        R0 = Rb @ self.cam_rot @ MJ_TO_CV
        p0 = self.d.xpos[self.cam_body] + Rb @ self.cam_pos + self.base
        return R0 @ self.mount_R, p0 + R0 @ self.mount_t

    @_locked
    def project(self, q, world):
        R, p = self.camera(q)
        rvec, _ = cv2.Rodrigues(R.T)
        pts = np.asarray(world, float).reshape(-1, 3)
        return cv2.projectPoints(pts, rvec, -R.T @ p, self.K, self.dist)[0].reshape(-1, 2)

    @_locked
    def topdown(self, frame, q, centre_xy, z, half_mm=100):
        """Undistorted wrist image warped onto the plane z (m), 1 mm/px, centred on centre_xy (m).

        View pixel (u, v) is world x = cx + (half - v) mm, y = cy + (half - u) mm.
        Returns (view, valid_mask, to_world) where to_world(u, v) gives metres.
        """
        R, p = self.camera(q)
        cx, cy = np.asarray(centre_xy, float) * 1000
        size = 2 * half_mm
        corners_v = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        world = [np.array([cx + half_mm - v, cy + half_mm - u, z * 1000]) / 1000 for u, v in corners_v]
        cam = [R.T @ (w - p) for w in world]
        if min(c[2] for c in cam) <= 0.01:
            raise ValueError("table window not in front of the wrist camera")
        img = np.float32([(self.K @ c)[:2] / c[2] for c in cam])
        H = cv2.getPerspectiveTransform(img, corners_v)
        und = cv2.undistort(frame, self.K, self.dist)
        view = cv2.warpPerspective(und, H, (size, size))
        valid = np.full(frame.shape[:2], 255, np.uint8)
        # extra_mask_px: other image polygons that are not table (e.g. a held tile, layout_register.place_check)
        cv2.fillPoly(valid, [getattr(self, "finger_mask", FINGER_MASK_PX), *getattr(self, "extra_mask_px", [])], 0)
        valid = cv2.warpPerspective(valid, H, (size, size), flags=cv2.INTER_NEAREST)
        to_world = lambda u, v: np.array([cx + half_mm - v, cy + half_mm - u, z * 1000]) / 1000
        return view, valid > 0, to_world


def visible_marker_mask(view, valid, nominal_paper):
    """Mask a visible marker near the expected paper, including a clipped marker."""
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    dark = ((gray < 65) & valid).astype(np.uint8)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(dark)
    for index in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        if stats[index, cv2.CC_STAT_AREA] < 1500:
            break
        u, v = np.rint(centres[index]).astype(int)
        if not nominal_paper[v, u]:
            continue
        pixels = cv2.findNonZero((labels == index).astype(np.uint8))
        box = cv2.minAreaRect(pixels)
        short, long = sorted(box[1])
        if short < 25 or not 55 <= long <= 125:
            continue
        marker = np.zeros_like(dark)
        cv2.fillConvexPoly(marker, np.rint(cv2.boxPoints(box)).astype(np.int32), 1)
        # The view has 1 mm pixels. Cover the paper immediately around the
        # observed black square without relying on a fixed world-frame box.
        return cv2.dilate(marker, np.ones((21, 21), np.uint8)).astype(bool)
    return None


WRIST_SEARCH_MM = 45     # only look for the tile this close to the jaw centre (known-size matching)
WRIST_MATCH_MIN = 0.15    # minimum match score (fraction of the tile rectangle covered by edges/ink, less the ring)


def detect_tile_wrist(model, frame, q, z=0.014, half_mm=100, *, tile_size_mm=None):
    """Find tiles in a wrist frame. Positions are in the model's world (consistent with model.tip(q))."""
    from detect_tile import MARKER_PAPER, detect
    centre = model.tip(q)[:2]
    view, valid, to_world = model.topdown(frame, q, centre, z, half_mm)
    size = 2 * half_mm
    vv, uu = np.mgrid[0:size, 0:size]
    wx = centre[0] * 1000 + half_mm - vv
    wy = centre[1] * 1000 + half_mm - uu
    paper = (np.abs(wx) < MARKER_PAPER) & (np.abs(wy) < MARKER_PAPER)
    tiles, cand = detect(view, ignore=(~valid) | paper, to_world=to_world)
    if tile_size_mm is not None:
        # Only a tile near the jaws counts (the arm's own base can look like a tile at the edge of the view).
        tiles = [t for t in tiles if np.hypot(t["view_px"][0] - half_mm, t["view_px"][1] - half_mm) <= WRIST_SEARCH_MM]
        if not tiles:
            # A fold line or shadow touching the tile can merge with it into one oversized blob. Find the
            # tile by matching its known size, then re-detect inside a small window around that spot.
            from detect_tile import match_tile
            hit = match_tile(cand, tile_size_mm, (half_mm, half_mm), search_mm=WRIST_SEARCH_MM)
            if hit is not None and hit[3] >= WRIST_MATCH_MIN:
                r_win = np.hypot(*tile_size_mm) / 2 + 4
                outside = np.hypot(uu - hit[0], vv - hit[1]) > r_win
                tiles, _ = detect(view, ignore=(~valid) | paper | outside, to_world=to_world)
                for t in tiles:
                    t["method"] = "windowed"
    if not tiles and tile_size_mm is not None:
        observed_marker = visible_marker_mask(view, valid, paper)
        if observed_marker is not None:
            candidates, _ = detect(view, ignore=(~valid) | observed_marker, to_world=to_world)
            size_mm = np.asarray(tile_size_mm)
            tiles = [t for t in candidates if np.all(np.abs(t["size_mm"] / size_mm - 1) <= 0.30)]
    return tiles, view, valid


FIT_YAWS_DEG = np.arange(0.0, 180.0, 2.0)
FIT_MIN_VISIBLE = 0.35    # fraction of the 30 x 22 mm rectangle that must be on visible table
FIT_MIN_AREA = 0.6        # (green - not green) / visible pixels inside the rectangle
FIT_MIN_EDGE = 0.6        # fraction of the visible rectangle border on an edge
FIT_NMS_MM = 15.0         # two fits closer than this are the same tile (wall neighbours are 22 mm apart)


FIT_WALL_YAW_TOL_DEG = 20.0   # wall stacks: only angles this close to the slot's (model error plus a crooked stack)


def fit_tile_wrist(model, frame, q, z=0.014, half_mm=100, *, tile_size_mm=(30.0, 22.0), search_mm=None,
                   yaw_deg=None, yaw_tol_deg=FIT_WALL_YAW_TOL_DEG, min_area=None, min_edge=None):
    """Known-size fit of tile backs in a wrist frame, for tiles partly hidden by the jaws.

    2026-12-15: on the right arm the target sits against the jaw tips at hover and is half hidden once
    centred. detect_tile_wrist drops the jaw mask plus 9 mm and everything within 12 mm of the black
    jaw edges, so it lost the tile or measured a clipped piece (centre 5 mm too far forward). Here a
    30 x 22 mm rectangle is slid over the top-down view at every angle: pixels hidden by the jaws are
    neutral, the visible part must be green inside, and the visible border must lie on edges (between
    touching wall tiles the border is only a thin dark line). Positions are in the model's world.

    yaw_deg (2026-12-15, real run 20261215-211704 W04: the stack under the jaws was mostly hidden and the box
    was fitted turned 90 deg): when the tile's angle is known (a wall slot), only angles within yaw_tol_deg
    of it are tried.

    min_area, min_edge: other limits than FIT_MIN_AREA and FIT_MIN_EDGE (stand_tile.washed_tile).
    """
    min_area = FIT_MIN_AREA if min_area is None else min_area
    min_edge = FIT_MIN_EDGE if min_edge is None else min_edge
    search_mm = WRIST_SEARCH_MM if search_mm is None else search_mm
    centre = model.tip(q)[:2]
    view, valid, to_world = model.topdown(frame, q, centre, z, half_mm)
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255)) > 0
    vis = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 20, 60) | cv2.Canny(green.astype(np.uint8) * 255, 50, 150)
    E = ((cv2.dilate(edge, np.ones((3, 3), np.uint8)) > 0) & vis).astype(np.float32)
    A = np.where(vis, np.where(green, 1.0, -1.0), 0.0).astype(np.float32)
    V = vis.astype(np.float32)
    L, S = tile_size_mm
    size = 2 * half_mm
    vv, uu = np.mgrid[0:size, 0:size]
    near = np.hypot(uu - half_mm, vv - half_mm) <= search_mm
    best = np.full((size, size), -9.0, np.float32)
    parts = np.zeros((size, size, 4), np.float32)   # yaw, area, edge, visible
    r = int(np.ceil(np.hypot(L, S) / 2)) + 2
    yaws = FIT_YAWS_DEG if yaw_deg is None else \
        [y for y in FIT_YAWS_DEG if abs((y - yaw_deg + 90) % 180 - 90) <= yaw_tol_deg]
    for yaw in yaws:
        a = np.deg2rad(yaw)
        du, dv = -np.sin(a), -np.cos(a)            # long axis in the view (u = -y, v = -x)
        pu, pv = -dv, du
        poly = np.round(np.array([(r + s1 * L / 2 * du + s2 * S / 2 * pu, r + s1 * L / 2 * dv + s2 * S / 2 * pv)
                                  for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) * 8).astype(np.int32)
        k = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        b = np.zeros_like(k)
        cv2.fillPoly(k, [poly], 1, shift=3)
        cv2.polylines(b, [poly], True, 1, 2, shift=3)
        kf, bf = k.astype(np.float32), b.astype(np.float32)
        f = lambda img, ker: cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_CONSTANT)
        avis = f(V, kf)
        frac = avis / kf.sum()
        sa = f(A, kf) / np.maximum(avis, 1)
        se = f(E, bf) / np.maximum(f(V, bf), 1)
        score = np.where((frac >= FIT_MIN_VISIBLE) & (sa >= min_area) & (se >= min_edge) & near, sa + se, -9.0)
        better = score > best
        best[better] = score[better]
        parts[better] = np.stack([np.full_like(sa, yaw), sa, se, frac], -1)[better]
    tiles = []
    order = np.argsort(best, axis=None)[::-1]
    for idx in order:
        j, i = divmod(int(idx), size)
        if best[j, i] <= 0:
            break
        if any(np.hypot(i - t["view_px"][0], j - t["view_px"][1]) < FIT_NMS_MM for t in tiles):
            continue
        yaw, sa, se, frac = parts[j, i]
        x, y = to_world(i, j)[:2] * 1000
        tiles.append(dict(x_mm=round(float(x), 1), y_mm=round(float(y), 1), z_top_mm=z * 1000,
                          yaw_deg=round(float((yaw + 90) % 180 - 90), 1), size_mm=[L, S],
                          fill=round(float(sa), 2), edge=round(float(se), 2), visible=round(float(frac), 2),
                          view_px=[float(i), float(j)], method="size_fit"))
        if len(tiles) >= 6:
            break
    return tiles, view, valid


MARKER_BLACK_MM = 96.0     # ArUco DICT_4X4_50 id 0, black square side
WRIST_MARKER_MIN = 0.30    # minimum known-size match score for a tile measured against the marker


def _find_marker_quad(gray):
    """Outer corners of the marker's black square in an undistorted wrist image, ordered TL, TR, BR, BL of
    the canonical marker (checked against its cell pattern; a tile may cover a couple of cells). None if unsure."""
    dark = cv2.morphologyEx((gray < 70).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    h, w = gray.shape
    cands = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 5000 and st[i, 0] > 3 and st[i, 1] > 3
             and st[i, 0] + st[i, 2] < w - 3 and st[i, 1] + st[i, 3] < h - 3]   # the arm housing touches the border
    if not cands:
        return None
    i = max(cands, key=lambda i: st[i, cv2.CC_STAT_AREA])
    cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(cnt[0])          # bridges the notch a tile on the border makes
    eps = 0.01 * cv2.arcLength(hull, True)
    for _ in range(60):
        q = cv2.approxPolyDP(hull, eps, True)
        if len(q) <= 4:
            break
        eps *= 1.15
    if len(q) != 4:
        return None
    q = q.reshape(-1, 2).astype(np.float32)
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, 6)
    bits = (mk[1:5, 1:5] > 127).astype(int)
    best = None
    for start in range(4):
        for step in (1, -1):
            qq = np.array([q[(start + step * k) % 4] for k in range(4)], np.float32)
            H = cv2.getPerspectiveTransform(qq, np.float32([[0, 0], [60, 0], [60, 60], [0, 60]]))
            rect = cv2.warpPerspective(gray, H, (60, 60))
            thr = (np.percentile(rect, 10) + np.percentile(rect, 90)) / 2
            obs = np.array([[np.median(rect[10 * r + 13:10 * r + 18, 10 * c + 13:10 * c + 18]) > thr
                             for c in range(4)] for r in range(4)]).astype(int)
            score = int((obs == bits).sum())
            if best is None or score > best[0]:
                best = (score, qq)
    return best[1] if best[0] >= 12 else None


def detect_tile_on_marker_wrist(model, frame, q, tile_size_mm=(30.0, 22.0), thick_mm=14.0):
    """Measure a tile lying on or across the marker from a wrist frame taken above it.

    The marker's corners give the camera pose relative to the table exactly, so the marker can be
    rendered and subtracted: ivory over black and the tile's darker-than-paper top over white both
    show. A known-size box is fitted on the tile-top plane. The result is converted into the model's
    world (via model.camera(q)) so it is consistent with model.tip(q), like detect_tile_wrist.
    Returns ([tile], debug_view) or ([], None).
    """
    und = cv2.undistort(frame, model.K, model.dist)
    gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    quad = _find_marker_quad(gray)
    if quad is None:
        return [], None
    hb = MARKER_BLACK_MM / 2
    obj = np.float32([[-hb, hb, 0], [hb, hb, 0], [hb, -hb, 0], [-hb, -hb, 0]])
    ok, rvec, tvec = cv2.solvePnP(obj, quad, model.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return [], None
    Rm, _ = cv2.Rodrigues(rvec)
    tm = tvec.ravel()
    cam_m = -Rm.T @ tm                                   # camera centre in the marker frame, mm
    # A dark shape mistaken for the marker gives an absurd camera pose. 2026-11-23: that made the parallax
    # shift below thousands of pixels and the box search ran for minutes (2 GB). Check the pose against the
    # arm model's own camera position, and keep the shift bounded.
    Rc0, pc0 = model.camera(q)
    cam_world_z = float(pc0[2] * 1000)
    if not (60.0 <= cam_m[2] <= 450.0) or abs(cam_m[2] - cam_world_z) > 60.0:
        return [], None
    PX, HW = 2.0, 110.0                                  # rectified tile-top plane: 2 px/mm, +-110 mm
    A = np.array([[1 / PX, 0, -HW], [0, -1 / PX, HW], [0, 0, 1]])
    Ht = model.K @ np.column_stack([Rm[:, 0], Rm[:, 1], Rm[:, 2] * thick_mm + tm]) @ A
    size = (int(2 * HW * PX), int(2 * HW * PX))
    Hinv = np.linalg.inv(Ht)
    top = cv2.warpPerspective(und, Hinv, size)
    valid = np.full(frame.shape[:2], 255, np.uint8)
    cv2.fillPoly(valid, [getattr(model, "finger_mask", FINGER_MASK_PX)], 0)
    valid = cv2.warpPerspective(valid, Hinv, size, flags=cv2.INTER_NEAREST) > 0
    MARG = 30.0
    can = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, int(MARKER_BLACK_MM * PX))
    can = cv2.copyMakeBorder(can, int(MARG * PX), int(MARG * PX), int(MARG * PX), int(MARG * PX), cv2.BORDER_CONSTANT, value=255)
    half = can.shape[0] / 2 / PX
    Ac = np.array([[1 / PX, 0, -half], [0, -1 / PX, half], [0, 0, 1]])
    exp = cv2.warpPerspective(can.astype(np.float32) / 255,
                              Hinv @ model.K @ np.column_stack([Rm[:, 0], Rm[:, 1], tm]) @ Ac, size, borderValue=-1)
    inside = exp >= 0
    expc = np.clip(exp, 0, 1)
    tg = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not (inside & (exp < 0.1)).any() or not (inside & (exp > 0.9)).any():
        return [], None
    blk = np.median(tg[inside & (exp < 0.1)])
    wht = np.median(tg[inside & (exp > 0.9)])
    if wht - blk < 40:
        return [], None
    edge = cv2.dilate((cv2.Canny((expc * 255).astype(np.uint8), 50, 150) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    on_black = (tg - (blk + (wht - blk) * expc) > 0.35 * (wht - blk)) & inside & (exp < 0.5) & ~edge & valid
    W = ((((exp > 0.9) | ~inside) & ~edge) & valid).astype(np.float32)
    local = cv2.boxFilter(tg * W, -1, (81, 81), normalize=False) / np.maximum(cv2.boxFilter(W, -1, (81, 81), normalize=False), 1)
    on_white = (local - tg > 18) & (W > 0)
    cand = (on_black | on_white).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand[~valid] = 0
    # Start from the jaws' position (the arm hovers above the tile) and the ivory-on-black pixels near it.
    Rc, pc = model.camera(q)
    def world_to_marker(pw_m):
        return Rm.T @ ((Rc.T @ (np.asarray(pw_m) - pc)) * 1000 - tm)
    tip_m = world_to_marker(model.tip(q))
    tip_px = np.array([(tip_m[0] + HW) * PX, (HW - tip_m[1]) * PX])
    ys, xs = np.nonzero(on_black)
    near = np.hypot(xs - tip_px[0], ys - tip_px[1]) < 45 * PX
    cen = (float(np.median(xs[near])), float(np.median(ys[near]))) if near.sum() > 50 else (float(tip_px[0]), float(tip_px[1]))
    mx0, my0 = cen[0] / PX - HW, HW - cen[1] / PX
    sh = (np.array([mx0, my0]) - cam_m[:2]) * (thick_mm / max(cam_m[2] - thick_mm, 1.0))
    sh = sh * min(1.0, 15.0 / max(float(np.linalg.norm(sh)), 1e-9))   # a real tile's sides show < 15 mm
    L, Wd = max(tile_size_mm) * PX, min(tile_size_mm) * PX
    best = None
    for fr in (0.0, 0.5, 1.0):
        s_px = (sh[0] * fr * PX, -sh[1] * fr * PX)
        from detect_tile import match_tile
        r = match_tile(cand, (L, Wd), cen, search_mm=25 * PX, shift_px=s_px, step_deg=3)
        if r is not None and (best is None or r[3] > best[0][3]):
            best = (r, s_px)
    if best is None or best[0][3] < WRIST_MARKER_MIN:
        return [], top
    (u, v, deg, score), s_px = best
    mx, my = u / PX - HW, HW - v / PX
    a = np.radians(deg)
    axis_m = np.array([np.cos(a), -np.sin(a), 0.0])
    # marker frame (mm) -> camera -> model world (m)
    p_world = Rc @ ((Rm @ np.array([mx, my, thick_mm]) + tm) / 1000) + pc
    d_world = Rc @ (Rm @ axis_m)
    yaw = (np.degrees(np.arctan2(d_world[1], d_world[0])) + 90) % 180 - 90
    vis = top.copy()
    cv2.polylines(vis, [np.int32(cv2.boxPoints(((u, v), (L, Wd), deg)))], True, (0, 0, 255), 2)
    tile = dict(x_mm=round(float(p_world[0] * 1000), 1), y_mm=round(float(p_world[1] * 1000), 1), z_top_mm=thick_mm,
                yaw_deg=round(float(yaw), 1), size_mm=[float(max(tile_size_mm)), float(min(tile_size_mm))],
                fill=round(float(score), 2), method="marker",
                marker_frame_mm=[round(float(mx), 1), round(float(my), 1)])
    return [tile], vis



WRIST_EDGE_MIN = 2.0       # min edge contrast of the fitted box's three weakest sides, relative to the median gradient
WRIST_EDGE_SEARCH_MM = 30  # tile centres considered this close to the jaw tip
WRIST_INK_MIN_PX = 40      # print pixels (1 mm^2 each) needed to anchor the fit on the tile's face


def _ink_anchor(view, valid, centre_px, search_mm):
    """Centre and long-axis angle (view degrees) of the print on a face-up tile, or None.

    The face print (dark strokes and red characters) is the most contrasty thing on an ivory tile, and the
    characters are stacked along the tile's long axis, so the print's principal axis is the long axis."""
    f = view.astype(np.float32)
    gray = f.mean(-1)
    paper = float(np.median(gray[valid]))
    red = f[..., 2] - np.maximum(f[..., 0], f[..., 1])
    # Thin dark strokes (black-hat), not the tile's grey side faces or shadows, which are wide.
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    ink = ((((gray < 0.6 * paper) & (hat > 70)) | ((red > 35) & (hat > 25))) & valid).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink)
    h, w = gray.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < 3 or area > 250 or max(bw, bh) > 26:          # marker squares, housing and shadows are larger
            continue
        if np.hypot(cen[i][0] - centre_px[0], cen[i][1] - centre_px[1]) > search_mm:
            continue
        keep[i] = True
    if not keep.any():
        return None
    # The characters of one tile lie within ~25 mm of each other: keep the largest group.
    idx = np.nonzero(keep)[0]
    pts = cen[idx]
    groups = [idx[np.hypot(*(pts - pts[j]).T) <= 22] for j in range(len(idx))]
    grp = max(groups, key=lambda g: st[g, cv2.CC_STAT_AREA].sum())
    mask = np.isin(lab, grp)
    ys, xs = np.nonzero(mask)
    if len(xs) < WRIST_INK_MIN_PX:
        return None
    c = np.array([xs.mean(), ys.mean()])
    ev, evec = np.linalg.eigh(np.cov(np.vstack([xs - c[0], ys - c[1]])))
    elong = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
    ax = evec[:, 1]
    return c, float(np.degrees(np.arctan2(ax[1], ax[0])) % 180), elong, mask


def detect_tile_edges_wrist(model, frame, q, tile_size_mm=(30.0, 22.0), thick_mm=14.0, half_mm=60,
                            search_mm=WRIST_EDGE_SEARCH_MM):
    """Measure a face-up tile from a wrist frame taken above it, without the marker.

    The tile-top plane is rectified at 1 mm/px. The print on the face anchors the search (its centre and
    principal axis); the known 30 x 22 mm box is then fitted to the outline, scoring each side separately by
    the gradient across it with the print masked out, so the box needs contrast on all four sides. If the
    print is too elongation-ambiguous both axes are tried. Positions are in the model's world, like
    detect_tile_wrist. Returns ([tile], vis) or ([], vis).
    """
    centre = model.tip(q)[:2]
    view, valid, to_world = model.topdown(frame, q, centre, thick_mm / 1000, half_mm)
    vis = view.copy()
    anchor = _ink_anchor(view, valid, (half_mm, half_mm), search_mm)
    if anchor is None:
        return [], vis
    c0, deg0, elong, ink = anchor
    f = cv2.GaussianBlur(view.astype(np.float32), (0, 0), 1.0)
    gx = np.stack([cv2.Sobel(f[..., k], cv2.CV_32F, 1, 0, ksize=3) for k in range(3)], -1)
    gy = np.stack([cv2.Sobel(f[..., k], cv2.CV_32F, 0, 1, ksize=3) for k in range(3)], -1)
    bad = (cv2.dilate((~valid).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) | \
          (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    mag = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    ref = max(float(np.median(mag[~bad])), 1.0)
    clip = 8.0 * ref
    L, W = float(max(tile_size_mm)), float(min(tile_size_mm))
    size = 2 * half_mm
    vv, uu = np.mgrid[0:size, 0:size]
    near = np.hypot(uu - c0[0], vv - c0[1]) <= 6
    k = int(np.ceil(np.hypot(L, W) / 2)) + 2
    bases = [deg0] if elong >= 1.4 else [deg0, deg0 + 90]
    best = None
    for base in bases:
        for deg in np.arange(base - 10, base + 10.01, 1.0):
            a = np.radians(deg)
            ax, ay = np.cos(a), np.sin(a)
            sides = []
            for (nx, ny), off, half_len in (((-ay, ax), W / 2, L / 2), ((ay, -ax), W / 2, L / 2),
                                             ((ax, ay), L / 2, W / 2), ((-ax, -ay), L / 2, W / 2)):
                g = np.minimum(np.abs(gx * nx + gy * ny).max(-1), clip)
                g[bad] = 0
                kern = np.zeros((2 * k + 1, 2 * k + 1), np.float32)
                tx, ty = -ny, nx
                for s_ in np.arange(-half_len + 3, half_len - 3 + 1e-6, 1.0):   # skip 3 mm at the corners
                    px, py = nx * off + tx * s_, ny * off + ty * s_
                    x0, y0 = int(np.floor(px)), int(np.floor(py))
                    fx, fy = px - x0, py - y0
                    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                        kern[k + y0 + dy, k + x0 + dx] += wgt
                kern /= kern.sum()
                sides.append(cv2.filter2D(g, -1, kern, borderType=cv2.BORDER_CONSTANT))
            srt = np.sort(np.stack(sides), axis=0)
            score = srt[:3].mean(0)
            score[~near] = -1
            v, u = np.unravel_index(int(np.argmax(score)), score.shape)
            if best is None or score[v, u] > best[3]:
                best = (int(u), int(v), float(deg % 180), float(score[v, u]), srt[:, v, u] / ref)
    u, v, deg, sc, side_rel = best
    rel = sc / ref
    if rel < WRIST_EDGE_MIN:
        # Outline too faint: fall back on the print alone (centre within ~2 mm, angle within a few degrees).
        u, v, deg, how = float(c0[0]), float(c0[1]), deg0, "print"
        if elong < 1.4:
            cv2.circle(vis, (int(u), int(v)), 3, (0, 165, 255), -1)
            return [], vis
    else:
        how = "edges"
    cv2.polylines(vis, [np.int32(cv2.boxPoints(((u, v), (L, W), deg)))], True, (0, 0, 255), 1)
    p = to_world(u, v)
    a = np.radians(deg)
    d = to_world(u + np.cos(a), v + np.sin(a)) - p
    yaw = (np.degrees(np.arctan2(d[1], d[0])) + 90) % 180 - 90
    a0 = np.radians(deg0)
    d0 = to_world(c0[0] + np.cos(a0), c0[1] + np.sin(a0)) - to_world(*c0)
    tile = dict(x_mm=round(float(p[0] * 1000), 1), y_mm=round(float(p[1] * 1000), 1), z_top_mm=thick_mm,
                yaw_deg=round(float(yaw), 1), size_mm=[L, W], fill=round(float(rel), 2), method=how,
                side_contrast=np.round(side_rel, 1).tolist(),
                print_yaw_deg=round(float((np.degrees(np.arctan2(d0[1], d0[0])) + 90) % 180 - 90), 1),
                print_elong=round(elong, 2))
    return [tile], vis
