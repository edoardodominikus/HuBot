"""Fit the real-to-sim joint map from wrist-camera views of the table marker.

Model per arm joint j:  q_j = s_j * (raw_j - c_j) * 2*pi/4096.
The real wrist camera = simulated wrist_cam pose times a small correction
(rotation + translation, weakly tied to the CAD mount). Stage 1 fits camera
positions only to choose signs and zeros; stage 2 minimises marker-corner
reprojection error in pixels. Every 5th capture is held out for validation.

The wrist_roll zero cannot be separated from a camera rotation about the roll
axis using camera data alone; the CAD prior on the mount resolves it, so check
the reported mount rotation is small.
"""

import os
import argparse
import itertools
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SO101 = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
CPR = 4096 / (2 * np.pi)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])
# The real camera mount differs from the CAD one (about 5 cm further back on
# the 2026-11-18 arm), so the mount is treated as unknown: loose priors only.
ROT_SIGMA = np.deg2rad(60.0)
POS_SIGMA = 0.08
JAW_TIP = np.array([-0.0081, 0.0, -0.1018])  # fixed-jaw tip in the gripper body frame


class ArmCamera:
    def __init__(self, base):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robots/robotstudio_so101/so101.xml"))
        self.d = mujoco.MjData(self.m)
        self.base = np.asarray(base, float)
        self.qadr = [self.m.joint(n).qposadr[0] for n in ARM]
        cam = self.m.camera("wrist_cam")
        self.body = cam.bodyid[0]
        self.cam_pos = cam.pos.copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, cam.quat)
        self.cam_rot = R.reshape(3, 3)
        self.limits = np.array([self.m.joint(n).range for n in ARM])
        self.gripper = self.m.body("gripper").id

    def tip(self, q):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.gripper] + self.d.xmat[self.gripper].reshape(3, 3) @ JAW_TIP + self.base

    def camera(self, q):
        """OpenCV camera pose in world (rotation columns = camera axes, position)."""
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        Rb = self.d.xmat[self.body].reshape(3, 3)
        p = self.d.xpos[self.body] + Rb @ self.cam_pos + self.base
        return Rb @ self.cam_rot @ MJ_TO_CV, p


def marker_world_corners(mm):
    h = mm / 2000
    marker = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    # Marker +Y is world +X, marker +X is world -Y.
    return np.column_stack((marker[:, 1], -marker[:, 0], marker[:, 2]))


def measured_camera_position(rec):
    Rm = Rotation.from_rotvec(rec["rvec"]).as_matrix()
    c = -Rm.T @ np.array(rec["tvec_m"])
    return np.array([c[1], -c[0], c[2]])


class Problem:
    def __init__(self, records, arm, K, dist):
        self.rec = records
        self.arm = arm
        self.K, self.dist = K, dist
        self.raw = np.array([[r["raw"][k] for k in ARM] for r in records], float)
        self.corners = np.array([r["corners_px"] for r in records], float)
        self.world = [marker_world_corners(r["marker_mm"]) for r in records]
        self.cam_meas = np.array([measured_camera_position(r) for r in records])

    def q(self, signs, zero, i):
        return signs * (self.raw[i] - zero) / CPR

    def pose(self, signs, x, i, base_rot):
        zero, drot, dt = x[:5], x[5:8], x[8:11]
        R0, p0 = self.arm.camera(self.q(signs, zero, i))
        R = R0 @ base_rot @ Rotation.from_rotvec(drot).as_matrix()
        return R, p0 + R0 @ dt

    def project(self, R, p, world):
        rvec, _ = cv2.Rodrigues(R.T)
        tvec = -R.T @ p
        return cv2.projectPoints(world, rvec, tvec, self.K, self.dist)[0].reshape(-1, 2)

    def res_position(self, x, signs, idx):
        zero, dt = x[:5], x[5:8]
        out = []
        for i in idx:
            R0, p0 = self.arm.camera(self.q(signs, zero, i))
            out.extend(p0 + R0 @ dt - self.cam_meas[i])
        out.extend(dt / POS_SIGMA * 0.002)
        return np.array(out)

    def res_pixels(self, x, signs, idx, base_rot):
        out = []
        for i in idx:
            R, p = self.pose(signs, x, i, base_rot)
            out.extend((self.project(R, p, self.world[i]) - self.corners[i]).ravel())
        out.extend(x[5:8] / ROT_SIGMA)
        out.extend(x[8:11] / POS_SIGMA)
        return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", type=Path, default=SO101 / "diagnostics/wrist_marker_poses.jsonl")
    ap.add_argument("--calibration", type=Path, default=SO101 / "configs/calibration/so101_left.json")
    ap.add_argument("--intrinsics", type=Path, default=ROOT / "configs/wrist_camera.json")
    ap.add_argument("--base-mm", type=float, nargs=3, default=[-252.635, 170.0, 2.4])
    ap.add_argument("--gripper-raw", type=int, nargs=2, metavar=("CLOSED", "OPEN"), default=[2053, 2354],
                    help="Gripper raw readings closed and open (default from the 2026-11-18 touch run)")
    ap.add_argument("--output", type=Path, default=ROOT / "configs/real_joint_map.yaml")
    ap.add_argument("--touch-check", type=Path, nargs="*", default=[
        SO101 / "diagnostics/touch_run1_open_gripper/reference_poses.jsonl",
        SO101 / "diagnostics/touch_run1_open_gripper/check_pose.jsonl"],
        help="Touch captures (fixed-jaw tip on known points) used only to report tip accuracy")
    a = ap.parse_args()

    calib = json.loads(a.calibration.read_text())
    cam = json.loads(a.intrinsics.read_text())
    K, dist = np.array(cam["camera_matrix"]), np.array(cam["distortion_coefficients"])
    records = [json.loads(line) for line in a.poses.read_text().splitlines() if line.strip()]
    if len(records) < 15:
        raise SystemExit(f"Need at least 15 captures, have {len(records)} (30-40 recommended)")
    arm = ArmCamera(np.array(a.base_mm) / 1000)
    pb = Problem(records, arm, K, dist)
    held = list(range(4, len(records), 5))
    fit_idx = [i for i in range(len(records)) if i not in held]
    mid = np.array([(calib[n]["range_min"] + calib[n]["range_max"]) / 2 for n in ARM])

    # Stage 1: camera positions only; independent of how the camera is rotated.
    best = None
    for signs in itertools.product((1.0, -1.0), repeat=5):
        signs = np.array(signs)
        for roll0 in (0, 1024, 2048, 3072):
            x0 = np.r_[mid + [0, 0, 0, 0, roll0], np.zeros(3)]
            r = least_squares(pb.res_position, x0, args=(signs, fit_idx), x_scale=np.r_[[300] * 5, [0.01] * 3])
            if best is None or r.cost < best[0]:
                best = (r.cost, signs, r.x)
    cost1, signs, x1 = best
    pos_rms = np.sqrt(np.mean(np.square(pb.res_position(x1, signs, fit_idx)[:-3]))) * 1000
    print(f"Stage 1: signs {signs.astype(int).tolist()}, camera position RMS {pos_rms:.1f} mm")

    # Stage 2: pixels, trying the camera turned 0/90/180/270 deg about its optical axis.
    best2 = None
    for turn in (0, 90, 180, 270):
        base_rot = Rotation.from_euler("z", turn, degrees=True).as_matrix()
        x0 = np.r_[x1[:5], np.zeros(3), x1[5:8]]
        r = least_squares(pb.res_pixels, x0, args=(signs, fit_idx, base_rot), x_scale=np.r_[[100] * 5, [0.05] * 3, [0.01] * 3],
                          loss="soft_l1", f_scale=3.0)  # tolerant of a few poorly held captures
        if best2 is None or r.cost < best2[0]:
            best2 = (r.cost, turn, base_rot, r.x)
    _, turn, base_rot, x = best2
    zero = x[:5].copy()
    zero -= 4096 * np.round((zero - np.median(pb.raw, axis=0)) / 4096)
    x[:5] = zero

    def px_rms(idx):
        e = pb.res_pixels(x, signs, idx, base_rot)[: 8 * len(idx)]
        return float(np.sqrt(np.mean(np.square(e)) * 2))

    def pos_err(idx):
        errs = []
        for i in idx:
            _, p = pb.pose(signs, x, i, base_rot)
            errs.append(np.linalg.norm(p - pb.cam_meas[i]) * 1000)
        return np.array(errs)

    fit_px, held_px = px_rms(fit_idx), px_rms(held)
    fit_mm, held_mm = pos_err(fit_idx), pos_err(held)
    print(f"Stage 2: camera turned {turn} deg vs CAD; mount correction rotation "
          f"{np.degrees(np.linalg.norm(x[5:8])):.1f} deg, translation {np.linalg.norm(x[8:11]) * 1000:.1f} mm")
    print(f"Fit captures ({len(fit_idx)}): corner RMS {fit_px:.2f} px, camera position RMS {np.sqrt(np.mean(fit_mm ** 2)):.1f} mm")
    print(f"Held-out captures ({len(held)}): corner RMS {held_px:.2f} px, camera position RMS "
          f"{np.sqrt(np.mean(held_mm ** 2)):.1f} mm, max {held_mm.max():.1f} mm")
    for i in held:
        print(f"   held-out #{i}: camera position error {pos_err([i])[0]:.1f} mm")
    q_all = np.array([signs * (pb.raw[i] - zero) / CPR for i in range(len(records))])
    outside = np.any((q_all < arm.limits[:, 0] - 0.05) | (q_all > arm.limits[:, 1] + 0.05), axis=1)
    if outside.any():
        print(f"WARNING: {outside.sum()} captures map outside the sim joint limits: check signs/zeros")
    if np.degrees(np.linalg.norm(x[5:8])) > 10:
        print("WARNING: large mount rotation correction; wrist_roll zero may be absorbing camera mounting error")

    tip_errors = []
    for path in a.touch_check:
        if not Path(path).exists():
            continue
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line) if line.strip() else {}
            if rec.get("kind") != "point":
                continue
            raw = np.array([rec["raw"][k] for k in ARM], float)
            tip = arm.tip(signs * (raw - zero) / CPR) * 1000
            err = tip - np.array(rec["world_mm"])
            tip_errors.append(np.linalg.norm(err))
            print(f"   touch {rec.get('step', '?'):>5} {rec['world_mm']}: predicted fixed-jaw tip off by "
                  f"{np.linalg.norm(err):5.1f} mm (dx {err[0]:+.0f} dy {err[1]:+.0f} dz {err[2]:+.0f})")
    if tip_errors:
        print(f"Touch check: median {np.median(tip_errors):.1f} mm over {len(tip_errors)} touches "
              "(these touches had the gripper open and some tips off target, so treat as an upper bound)")

    joints = {n: {"sign": int(s), "raw_at_zero": round(float(c), 1),
                  "range_min": calib[n]["range_min"], "range_max": calib[n]["range_max"]}
              for n, s, c in zip(ARM, signs, zero)}
    closed, opened = a.gripper_raw
    joints["gripper"] = {"sign": 1 if opened > closed else -1, "raw_at_zero": closed,
                         "range_min": calib["gripper"]["range_min"], "range_max": calib["gripper"]["range_max"]}
    out = {
        "method": "wrist camera views of table ArUco marker",
        "source_poses": str(a.poses),
        "calibration": str(a.calibration),
        "wrist_intrinsics": str(a.intrinsics),
        "base_position_m": (np.array(a.base_mm) / 1000).tolist(),
        "wrist_camera_mount": {"turn_about_optical_axis_deg": turn,
                               "rotation_correction_rotvec": x[5:8].round(5).tolist(),
                               "translation_correction_m": x[8:11].round(5).tolist()},
        "fit": {"captures": len(fit_idx), "held_out": len(held),
                "corner_rms_px": round(fit_px, 3), "held_out_corner_rms_px": round(held_px, 3),
                "held_out_camera_position_rms_mm": round(float(np.sqrt(np.mean(held_mm ** 2))), 2)},
        "joints": joints,
    }
    a.output.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"Wrote {a.output}")


if __name__ == "__main__":
    main()
