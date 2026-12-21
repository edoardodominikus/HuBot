"""Plan a hover pose above a detected tile for the real left SO-101.

Detects the tile with the overhead camera, solves IK in the standalone SO-101
model through configs/real_joint_map.yaml (jaw tip above the tile, fingers
down, wrist roll unchanged), checks reviewed ranges, the move-size limit and
table clearance along the straight joint-space path, and writes the pose to
so101_workspace/configs/poses.json. It never moves the arm.

    python scripts/plan_hover.py --name hover_tile --height 80
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from detect_tile import TableView, detect, draw, grab  # noqa: E402
from fit_wrist_joint_map import JAW_TIP, ArmCamera  # noqa: E402
from real_arm_model import motion_settings  # noqa: E402

from xlerobot_mahjong.real_joints import JOINTS, RealJointMap  # noqa: E402

WS = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware"))
ARM = JOINTS[:5]
RANGE_MARGIN = 40          # stay this far inside the reviewed ranges, counts
MIN_TIP_Z_MM = 40          # jaw tip clearance along the path
MIN_LINK_Z_MM = 60         # link origin clearance along the path


def latest_rest():
    logs = sorted((WS / "diagnostics").glob("move-*.json"))
    for p in reversed(logs):
        d = json.loads(p.read_text())
        if d.get("status") == "PASS" and d.get("returned"):
            return {j: d["returned"][j] for j in ARM}, p.name
        if d.get("status") == "PASS" and d.get("start"):
            return {j: d["start"][j] for j in ARM}, p.name
    raise SystemExit("No previous move log to take the rest pose from")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="hover_tile")
    ap.add_argument("--height", type=float, default=80.0, help="Jaw tip height above the tile top, mm")
    ap.add_argument("--image", type=Path, help="Saved overhead frame instead of the live camera")
    ap.add_argument("--via", help="Existing pose in poses.json to pass through (keeps each leg under the move limit)")
    a = ap.parse_args()

    frame = cv2.imread(str(a.image)) if a.image else grab()
    view = TableView()
    top = view.warp(frame)
    tiles, _ = detect(top)
    if not tiles:
        raise SystemExit("No tile detected. Nothing written.")
    tile = tiles[0]
    out = ROOT / "outputs/tile_detect"
    cv2.imwrite(str(out / "plan_detect.png"), draw(top, tiles))
    goal = np.array([tile["x_mm"], tile["y_mm"], tile["z_top_mm"] + a.height]) / 1000
    print(f"Tile at ({tile['x_mm']:.1f}, {tile['y_mm']:.1f}) mm; target jaw tip {np.round(goal * 1000, 1).tolist()} mm")

    jm = RealJointMap()
    arm = ArmCamera(jm.base_position_m)
    m, d = arm.m, arm.d
    rest, src = latest_rest()
    rest_raw = np.array([rest[j] for j in ARM] + [2058])
    q0 = jm.raw_to_sim(rest_raw)[:5]
    motion = motion_settings(WS)
    ranges = np.array([motion["validated_ranges_raw"][j] for j in ARM], float)
    lo = jm.raw_to_sim(np.r_[ranges[:, 0] + RANGE_MARGIN, 2100])[:5]
    hi = jm.raw_to_sim(np.r_[ranges[:, 1] - RANGE_MARGIN, 2100])[:5]
    lim = np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)])[:4]

    def pose(q):
        d.qpos[:] = 0
        d.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[arm.gripper].reshape(3, 3)
        return d.xpos[arm.gripper] + R @ JAW_TIP + arm.base, R @ JAW_TIP / np.linalg.norm(JAW_TIP)

    def lowest_link(q):
        d.qpos[:] = 0
        d.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        return min(d.xpos[i][2] for i in range(3, m.nbody)) + arm.base[2]

    full = lambda q4: np.r_[q4, q0[4]]
    res = lambda q4: np.r_[(pose(full(q4))[0] - goal) * 100, (pose(full(q4))[1] - [0, 0, -1]) * 0.3]
    seeds = (q0[:4], [0.3, -0.5, 0.8, 1.0], [0.2, 0.0, 0.5, 1.2], [-0.5, 0.3, 0.2, 1.2])
    best = min((least_squares(res, np.clip(s, lim[:, 0] + 1e-3, lim[:, 1] - 1e-3), bounds=(lim[:, 0], lim[:, 1]))
                for s in seeds), key=lambda r: r.cost)
    q = full(best.x)
    p, f = pose(q)
    err = (p - goal) * 1000
    tilt = float(np.degrees(np.arccos(np.clip(-f[2], -1, 1))))
    raw_d = jm.sim_to_raw(np.r_[q, jm.raw_to_sim(rest_raw)[5]])
    raw = {j: int(raw_d[j]) for j in ARM}
    s = np.linspace(0, 1, 61)
    poses_path = WS / "configs/poses.json"
    poses = json.loads(poses_path.read_text())
    legs = [("rest", rest_raw[:5].astype(float))]
    if a.via:
        legs.append((a.via, np.array([poses[a.via]["raw"][j] for j in ARM], float)))
    legs.append((a.name, np.array([raw[j] for j in ARM], float)))
    tip_min = link_min = 1e9
    move = 0
    for (n0, r0), (n1, r1) in zip(legs, legs[1:]):
        qa = jm.raw_to_sim(np.r_[r0, 2058])[:5]
        qb = jm.raw_to_sim(np.r_[r1, 2058])[:5]
        tip_min = min(tip_min, min(pose(qa + t * (qb - qa))[0][2] for t in s) * 1000)
        link_min = min(link_min, min(lowest_link(qa + t * (qb - qa)) for t in s) * 1000)
        leg = int(max(abs(r1 - r0)))
        move = max(move, leg)
        print(f"  leg {n0} -> {n1}: largest change {leg} counts")
    route = " -> ".join(n for n, _ in legs)
    limit = motion["multi_joint"]["max_move_raw"]
    print(f"IK: tip error {np.round(err, 1).tolist()} mm, fingers {tilt:.1f} deg from vertical")
    print("Pose raw: " + ", ".join(f"{j} {raw[j]} ({raw[j] - rest[j]:+d})" for j in ARM))
    print(f"Path {route} (rest from {src}): lowest jaw tip {tip_min:.0f} mm, lowest link origin {link_min:.0f} mm; "
          f"largest leg {move} counts (limit {limit})")
    problems = []
    if np.linalg.norm(err) > 5:
        problems.append(f"IK misses the target by {np.linalg.norm(err):.0f} mm")
    if tilt > 25:
        problems.append(f"fingers {tilt:.0f} deg from vertical")
    if tip_min < MIN_TIP_Z_MM or link_min < MIN_LINK_Z_MM:
        problems.append("path comes too close to the table")
    if move > limit:
        problems.append(f"move of {move} counts exceeds max_move_raw {limit}")
    if problems:
        raise SystemExit("Not written: " + "; ".join(problems))

    poses[a.name] = {
        "via": a.via,
        "raw": raw,
        "intended_jaw_tip_world_mm": np.round(goal * 1000, 1).tolist(),
        "fingers_from_vertical_deg": round(tilt, 1),
        "tile": {k: tile[k] for k in ("x_mm", "y_mm", "z_top_mm", "yaw_deg", "size_mm")},
        "source": f"plan_hover.py {datetime.now().isoformat(timespec='seconds')}: overhead RGB tile detection, "
                  f"IK through real_joint_map.yaml (about 1-2 cm), wrist roll kept at rest. Path {route}: "
                  f"jaw tip >= {tip_min:.0f} mm, links >= {link_min:.0f} mm.",
    }
    poses_path.write_text(json.dumps(poses, indent=2) + "\n")
    print(f"Wrote pose {a.name} to {poses_path}")
    print(f"Run with: --pose {a.via + ',' if a.via else ''}{a.name}")


if __name__ == "__main__":
    main()
