"""Would an 80 x 55 x 57 cm table (robots on the 80 cm edge) reduce arm occlusion?

For the current 55 cm table and the 80 cm table with the arms 34, 45 and 55 cm apart:
  1. reach: IK on the real left-arm model (reviewed joint ranges, right arm mirrored)
     for a top-down grasp over every robot hand slot (17), every wall stack of the full
     ring (44) and the robot discard row (4). A target counts if either arm reaches it
     within 5 mm with the fingers within 30 deg of vertical.
  2. camera: the demos.camera_placement visibility sweep with both arms folded.

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 PYTHONPATH=src:. python -m demos.table80_study
"""

import csv
import json
import sys

import numpy as np

from demos import camera_placement as cp
from xlerobot_mahjong.scene import ROOT

sys.path.insert(0, str(ROOT / "outputs/yolo_table_layout"))
import make_ring_layout as ring  # noqa: E402

OUT = ROOT / "outputs/table80"
CONFIGS = [  # (label, table width along the robot edge, arm spacing, table height)
    ("55 table, arms 34 cm apart", 0.55, 0.34, 0.45),
    ("80 table, arms 34 cm apart", 0.80, 0.34, 0.57),
    ("80 table, arms 45 cm apart", 0.80, 0.45, 0.57),
    ("80 table, arms 55 cm apart", 0.80, 0.55, 0.57),
]
BEHIND_M = [0.10, 0.20, 0.30]
HEIGHT_M = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
AIM_X_M = [0.0, 0.05, 0.10]
REFERENCE = {"pos": [-0.525, 0.0, 0.80], "aim": [0.05, 0.0, 0.015]}   # the 55-table recommendation
GRASP_Z = 0.021


def xy(a_cm, b_cm):
    return np.array([a_cm / 100 - 0.275, b_cm / 100 - 0.275])


def targets():
    t = [("hand slot %d" % (k + 1), xy(17.1, 9.1 + 2.3 * k)) for k in range(17)]
    for side, pts in (("near", ring.near), ("right", ring.right), ("far", ring.far), ("left", ring.left)):
        t += [(f"{side} wall stack {i + 1}", xy(a, b)) for i, (a, b) in enumerate(pts)]
    t += [(f"robot discard {i + 1}", xy(31.5, b)) for i, b in enumerate((26.7, 29.1, 31.5, 33.9))]
    return t


def reach_check(spacing):
    model = cp.RealArmModel(arm="left")
    model.base = np.array([-0.252635, spacing / 2, 0.0024])
    rows = []
    for name, p in targets():
        ok = {}
        for arm, sign in (("left", 1), ("right", -1)):   # right arm = mirror image of the left
            goal = np.array([p[0], sign * p[1], GRASP_Z])
            _, err, tilt = model.ik(goal, 0.0, [0.0, 0.0, 0.5, 1.0])
            ok[arm] = bool(err < 0.005 and tilt < 30)
        rows.append({"target": name, "left": ok["left"], "right": ok["right"], "either": ok["left"] or ok["right"]})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(CONFIGS) * (1 + len(BEHIND_M) * len(HEIGHT_M) * len(AIM_X_M))
    n = 0
    summary = []
    for label, width, spacing, height in CONFIGS:
        tag = f"w{int(width * 100)}_s{int(spacing * 100)}"
        reach = reach_check(spacing)
        missed = [r["target"] for r in reach if not r["either"]]
        ev = cp.Evaluator(table_width=width, arm_spacing=spacing, table_height=height)
        sweep = []
        for pos, aim in [(REFERENCE["pos"], REFERENCE["aim"])] + [
            ([-0.275 - b, 0.0, h], [ax, 0.0, 0.015]) for b in BEHIND_M for h in HEIGHT_M for ax in AIM_X_M
        ]:
            n += 1
            print(f"progress {n}/{total}", flush=True)
            r, _ = ev.evaluate(pos, aim)
            sweep.append({**cp.table_coords(pos, aim), **r, "pos": pos, "aim": aim})
        ref, grid = sweep[0], sweep[1:]
        full = [r for r in grid if r["in_frame"] == 144] or grid
        best = max(full, key=lambda r: (r["faces_ok"], -r["arm_blocked"], r["min_face_px"], -r["height_above_table_cm"]))
        for key, r in (("reference", ref), ("best", best)):
            rep = ev.evaluate(r["pos"], r["aim"])[1]
            title = (f"{label} | {key}: {r['behind_robot_edge_cm']} cm behind, {r['height_above_table_cm']} cm high | "
                     f"faces {r['faces_ok']}/34 blocked {r['arm_blocked']}")
            ev.picture(r["pos"], r["aim"], rep, OUT / f"{tag}_{key}.png", title)
        ev.renderer.close()
        ev.scene.close()
        with open(OUT / f"{tag}_sweep.csv", "w", newline="") as f:
            keys = [k for k in grid[0] if k not in ("pos", "aim", "blocked_tiles")]
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(grid)
        summary.append({"config": label, "tag": tag, "unreachable": missed,
                        "reach_left": sum(r["left"] for r in reach), "reach_right": sum(r["right"] for r in reach),
                        "targets": len(reach), "reference": {k: ref[k] for k in ref if k not in ("pos", "aim")},
                        "best": {k: best[k] for k in best if k not in ("pos", "aim")}})
        print(json.dumps(summary[-1]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
