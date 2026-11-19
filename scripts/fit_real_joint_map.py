"""Fit per-joint sign and zero for the real SO-101 from hand-posed reference poses.

Input is the JSONL written by so101_workspace/scripts/capture_reference_poses.py:
  point         fixed-jaw tip touching a known world point (mm)
  roll          fingers straight down, jaws closing along world Y
  gripper_*     closed and open gripper readings

Model, per arm joint j:  q_j = s_j * (raw_j - c_j) * 2*pi/4096.
Unknowns: signs s (searched over all 32 combinations), zeros c (5) and the
touch point on the fixed jaw (3, weakly regularised to the model's jaw tip).
"""

import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
COUNTS_PER_RAD = 4096 / (2 * np.pi)
JAW_TIP = np.array([-0.0081, 0.0, -0.1018])  # fixed_jaw_sph_tip1 + radius, gripper body frame
TIP_PRIOR_M = 0.010
ROLL_WEIGHT_M = 0.03  # 1 rad of roll-reference error counts like 30 mm


class Kinematics:
    def __init__(self, base):
        self.model = mujoco.MjModel.from_xml_path(
            str(ROOT / "assets/robots/robotstudio_so101/so101.xml")
        )
        self.data = mujoco.MjData(self.model)
        self.base = np.asarray(base, float)
        self.qadr = [self.model.joint(n).qposadr[0] for n in ARM_JOINTS]
        self.limits = np.array([self.model.joint(n).range for n in ARM_JOINTS])
        self.gripper = self.model.body("gripper").id
        self.site = self.model.site("gripperframe").id

    def pose(self, q):
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        body_pos = self.data.xpos[self.gripper] + self.base
        body_rot = self.data.xmat[self.gripper].reshape(3, 3)
        site_rot = self.data.site_xmat[self.site].reshape(3, 3)
        return body_pos, body_rot, site_rot


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    points = [r for r in records if r["kind"] == "point"]
    rolls = [r for r in records if r["kind"] == "roll"]
    grip = {r["kind"]: r["raw"]["gripper"] for r in records if r["kind"].startswith("gripper_")}
    return points, rolls, grip


def raw_matrix(records):
    return np.array([[r["raw"][n] for n in ARM_JOINTS] for r in records], float)


def residuals(x, signs, kin, raw_p, world_p, raw_r):
    zero, tip = x[:5], x[5:]
    out = []
    for raw, target in zip(raw_p, world_p):
        pos, rot, _ = kin.pose(signs * (raw - zero) / COUNTS_PER_RAD)
        out.extend(pos + rot @ tip - target)
    for raw in raw_r:
        _, _, site = kin.pose(signs * (raw - zero) / COUNTS_PER_RAD)
        down = site[:, 0] - [0, 0, -1]
        close = site[:, 2]
        out.extend(ROLL_WEIGHT_M * np.r_[down, close[0], close[2]])
    out.extend((tip - JAW_TIP) / TIP_PRIOR_M * 0.001)
    return np.array(out)


def fit(kin, raw_p, world_p, raw_r, calib):
    mid = np.array([(calib[n]["range_min"] + calib[n]["range_max"]) / 2 for n in ARM_JOINTS])
    # Wrist roll's range is the full turn, so its midpoint is arbitrary: try quarter turns.
    roll_starts = [0, 1024, 2048, 3072] if len(raw_r) else [0]
    results = []
    for signs in itertools.product((1.0, -1.0), repeat=5):
        signs = np.array(signs)
        best = None
        for roll in roll_starts:
            x0 = np.r_[mid + [0, 0, 0, 0, roll], JAW_TIP]
            r = least_squares(
                residuals, x0, args=(signs, kin, raw_p, world_p, raw_r), x_scale=np.r_[[200] * 5, [0.01] * 3]
            )
            if best is None or r.cost < best.cost:
                best = r
        results.append((best.cost, signs, best))
    results.sort(key=lambda t: t[0])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poses", type=Path)
    p.add_argument("calibration", type=Path, help="LeRobot calibration JSON, e.g. so101_left.json")
    p.add_argument("--base-mm", type=float, nargs=3, default=[-252.635, 170.0, 2.4])
    p.add_argument("--output", type=Path, default=ROOT / "configs/real_joint_map.yaml")
    p.add_argument("--check", type=Path, help="Held-out touches (JSONL) to test the fit; not used for fitting")
    a = p.parse_args()

    calib = json.loads(a.calibration.read_text())
    points, rolls, grip = load(a.poses)
    if len(points) < 6:
        raise SystemExit(f"Need at least 6 point captures, have {len(points)} (8-12 recommended)")
    kin = Kinematics(np.array(a.base_mm) / 1000)
    raw_p, world_p = raw_matrix(points), np.array([r["world_mm"] for r in points]) / 1000
    raw_r = raw_matrix(rolls)

    results = fit(kin, raw_p, world_p, raw_r, calib)
    cost, signs, best = results[0]
    zero, tip = best.x[:5], best.x[5:].copy()
    # The model is periodic in whole turns: take the zero nearest the captured readings.
    zero = zero - 4096 * np.round((zero - np.median(np.r_[raw_p, raw_r], axis=0)) / 4096)

    errors = []
    for rec, raw, target in zip(points, raw_p, world_p):
        q = signs * (raw - zero) / COUNTS_PER_RAD
        pos, rot, _ = kin.pose(q)
        err = (pos + rot @ tip - target) * 1000
        errors.append(np.linalg.norm(err))
        inside = np.all((q >= kin.limits[:, 0] - 0.05) & (q <= kin.limits[:, 1] + 0.05))
        print(f"  {rec['world_mm']} {rec.get('note', ''):<12} error {np.linalg.norm(err):5.1f} mm"
              + ("" if inside else "  (outside sim joint limits)"))
    rms = float(np.sqrt(np.mean(np.square(errors))))
    print(f"\nPoint RMS {rms:.1f} mm, max {max(errors):.1f} mm over {len(points)} touches, {len(rolls)} roll refs")
    print(f"Best signs {signs.astype(int).tolist()}, runner-up cost ratio {results[1][0] / max(cost, 1e-12):.1f}x")
    print(f"Touch point on fixed jaw (gripper frame, mm): {np.round(tip * 1000, 1).tolist()}")
    if not rolls:
        print("WARNING: no roll reference; wrist_roll zero is weakly determined.")
    ratio = results[1][0] / max(cost, 1e-12)
    if ratio < 2:
        differ = [n for n, s, t in zip(ARM_JOINTS, signs, results[1][1]) if s != t]
        print(f"WARNING: flipping {differ} fits almost as well ({ratio:.1f}x). "
              "Add poses that move those joints through a wider range.")

    if a.check:
        held, _, _ = load(a.check)
        for rec, raw in zip(held, raw_matrix(held)):
            pos, rot, _ = kin.pose(signs * (raw - zero) / COUNTS_PER_RAD)
            err = (pos + rot @ tip) * 1000 - np.array(rec["world_mm"])
            print(f"CHECK {rec['world_mm']}: predicted tip off by {np.linalg.norm(err):.1f} mm "
                  f"(dx {err[0]:+.1f}, dy {err[1]:+.1f}, dz {err[2]:+.1f})")

    joints = {}
    for n, s, c in zip(ARM_JOINTS, signs, zero):
        joints[n] = {"sign": int(s), "raw_at_zero": round(float(c), 1),
                     "range_min": calib[n]["range_min"], "range_max": calib[n]["range_max"]}
    g = calib["gripper"]
    if "gripper_closed" in grip:
        gsign = 1
        if "gripper_open" in grip:
            gsign = 1 if grip["gripper_open"] > grip["gripper_closed"] else -1
        joints["gripper"] = {"sign": gsign, "raw_at_zero": grip["gripper_closed"],
                             "range_min": g["range_min"], "range_max": g["range_max"]}
    else:
        print("WARNING: no 'g closed' capture; gripper map not written.")
    out = {
        "source_poses": str(a.poses),
        "calibration": str(a.calibration),
        "base_position_m": (np.array(a.base_mm) / 1000).tolist(),
        "touch_point_gripper_frame_m": tip.round(5).tolist(),
        "fit": {"point_rms_mm": round(rms, 2), "point_max_mm": round(float(max(errors)), 2),
                "points": len(points), "roll_refs": len(rolls)},
        "joints": joints,
    }
    a.output.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"Wrote {a.output}")


if __name__ == "__main__":
    main()
