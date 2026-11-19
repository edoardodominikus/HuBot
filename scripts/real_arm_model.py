"""Model of the real left SO-101 for planning: FK/IK, path checks and the wrist camera.

Built from the standalone SO-101 MJCF, configs/real_joint_map.yaml (joint zeros,
base position, fitted wrist-camera mount) and configs/wrist_camera.json (lens).
Raw joint values are LeRobot encoder counts; world is the table frame in metres
(+X away from the player, +Y to the player's left, +Z up) unless named _mm.
"""

import os
import functools
import json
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


def motion_settings(ws=None):
    """Joint ranges for planning: your own motion.json if present, else the committed left-arm reference.

    Only ranges and limits are read here. Motion approvals are enforced by hardware/scripts/arm_server.py,
    which always requires your own motion.json.
    """
    ws = Path(ws or WS)
    for name in ("motion.json", "motion.left-validated.json"):
        path = ws / "configs" / name
        if path.exists():
            return json.loads(path.read_text())
    raise FileNotFoundError(f"No motion settings in {ws / 'configs'}")
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
CPR = 4096 / (2 * np.pi)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])
JAW_TIP = np.array([-0.0081, 0.0, -0.1018])  # fixed-jaw tip in the gripper body frame
RANGE_MARGIN = 30
GRIPPER_RAW_ZERO = 2053  # real_joint_map.yaml gripper raw_at_zero (jaws just closed)
# Image region covered by the jaws in the wrist camera (excluded from detection).
# Traced from the 2026-11-19 hover frame (closed jaws), padded by the detector's 9 px dilation.
FINGER_MASK_PX = np.array([[300, 720], [300, 650], [420, 640], [600, 452], [690, 452], [860, 610], [960, 650], [960, 720]], np.int32)


def _locked(fn):
    """MjData is scratch space: one thread at a time per model instance."""
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper


class RealArmModel:
    def __init__(self, map_path=ROOT / "configs/real_joint_map.yaml", lens=ROOT / "configs/wrist_camera.json"):
        self._lock = threading.RLock()
        cfg = yaml.safe_load(Path(map_path).read_text())
        j = cfg["joints"]
        self.sign = np.array([j[n]["sign"] for n in ARM], float)
        self.zero = np.array([j[n]["raw_at_zero"] for n in ARM], float)
        self.base = np.array(cfg["base_position_m"], float)
        corr = ROOT / "configs/real_arm_corrections.yaml"
        if corr.exists():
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
        motion = motion_settings()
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
        f, p, R = at((grip_raw - GRIPPER_RAW_ZERO) / CPR)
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
        best = None
        for r in np.linspace(lim[0], lim[1], 721):
            qq = np.r_[q[:4], r]
            c = self.closing_dir(qq)
            ang = np.arctan2(c[1], c[0])
            diff = abs(((ang - want) + np.pi / 2) % np.pi - np.pi / 2)
            score = diff + 0.05 * abs(r - q[4])
            if best is None or score < best[0]:
                best = (score, r, diff)
        return best[1], float(np.degrees(best[2]))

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
        cv2.fillPoly(valid, [FINGER_MASK_PX], 0)
        valid = cv2.warpPerspective(valid, H, (size, size), flags=cv2.INTER_NEAREST)
        to_world = lambda u, v: np.array([cx + half_mm - v, cy + half_mm - u, z * 1000]) / 1000
        return view, valid > 0, to_world


def detect_tile_wrist(model, frame, q, z=0.015, half_mm=100):
    """Find tiles in a wrist frame. Positions are in the model's world (consistent with model.tip(q))."""
    from detect_tile import MARKER_PAPER, detect
    centre = model.tip(q)[:2]
    view, valid, to_world = model.topdown(frame, q, centre, z, half_mm)
    size = 2 * half_mm
    vv, uu = np.mgrid[0:size, 0:size]
    wx = centre[0] * 1000 + half_mm - vv
    wy = centre[1] * 1000 + half_mm - uu
    paper = (np.abs(wx) < MARKER_PAPER) & (np.abs(wy) < MARKER_PAPER)
    tiles, _ = detect(view, ignore=(~valid) | paper, to_world=to_world)
    return tiles, view, valid
