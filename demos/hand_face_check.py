"""How well does the D435i see the robot's OWN upright hand faces from each camera spot?

Upright hand tiles face the robot, so a high camera looks down on them and squashes
the 30 mm face height. For each camera pose this reports, over the 16 robot hand faces:
  view_deg      angle between the face normal and the line to the camera (0 = head on)
  face_h_px     smallest on-image face height (30 mm side), and face_w_px (22 mm side)
  hand_ok       hand faces >= 80 % visible
plus the whole-table scores from demos.camera_placement (faces_ok, arm_blocked, in_frame).

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 PYTHONPATH=src:. python -m demos.hand_face_check
"""

import csv
import json

import cv2
import numpy as np

from demos import camera_placement as cp
from xlerobot_mahjong.scene import ROOT

OUT = ROOT / "outputs/hand_face_check"
CONFIGS = [("55 table, arms 34 cm apart", dict(table_width=0.55, arm_spacing=0.34, table_height=0.45)),
           ("80 table, arms 45 cm apart", dict(table_width=0.80, arm_spacing=0.45, table_height=0.57))]
BEHIND_M = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
HEIGHT_M = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80]
AIM_X_M = [-0.03, 0.02, 0.07]
NAMED = {  # camera spots discussed so far
    "before (38 cm high)": ([-0.49, 0, 0.38], [-0.02, 0, 0.015]),
    "55 table pick (80 cm high)": ([-0.525, 0, 0.80], [0.05, 0, 0.015]),
    "80 table pick (60 cm high)": ([-0.375, 0, 0.60], [0.05, 0, 0.015]),
}


def hand_metrics(ev, report):
    cam = ev.d.cam_xpos[ev.cam]
    hs, ws, angles, ok = [], [], [], 0
    for i, p in enumerate(ev.cfg["player_placements"]):
        if p["zone"] != "robot_hand":
            continue
        frac, uv = report[i]
        body = ev.d.body(f"tile_{i}")
        normal = body.xmat.reshape(3, 3)[:, 2]
        to_cam = cam - body.xpos
        angles.append(np.degrees(np.arccos(normal @ to_cam / np.linalg.norm(to_cam))))
        # face corners in order: (-w,-l) (w,-l) (w,l) (-w,l); l is the 30 mm side
        hs.append(0.5 * (np.linalg.norm(uv[3] - uv[0]) + np.linalg.norm(uv[2] - uv[1])))
        ws.append(0.5 * (np.linalg.norm(uv[1] - uv[0]) + np.linalg.norm(uv[2] - uv[3])))
        ok += frac >= 0.8
    return {"hand_ok": ok, "view_deg_max": round(max(angles), 1),
            "face_h_px_min": round(min(hs), 1), "face_w_px_min": round(min(ws), 1)}


def hand_crop(ev, pos, aim, report, title):
    cp.look(ev.m, ev.cam, pos, aim)
    import mujoco
    mujoco.mj_forward(ev.m, ev.d)
    ev.renderer.update_scene(ev.d, camera=ev.cam)
    img = cv2.cvtColor(ev.renderer.render(), cv2.COLOR_RGB2BGR)
    pts = np.vstack([report[i][1] for i, p in enumerate(ev.cfg["player_placements"]) if p["zone"] == "robot_hand"])
    x0, y0 = np.maximum(pts.min(0).astype(int) - 25, 0)
    x1, y1 = np.minimum(pts.max(0).astype(int) + 25, [cp.W, cp.H])
    crop = img[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=1, fy=1)  # actual pixels, no upscaling
    canvas = np.full((crop.shape[0] + 30, max(crop.shape[1], 700), 3), 255, np.uint8)
    canvas[30:, :crop.shape[1]] = crop
    cv2.putText(canvas, title, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(CONFIGS) * (len(NAMED) + len(BEHIND_M) * len(HEIGHT_M) * len(AIM_X_M))
    n, summary = 0, {}
    for label, table in CONFIGS:
        ev = cp.Evaluator(**table)
        rows, crops = [], []
        poses = [(k, *v) for k, v in NAMED.items()] + [
            ("sweep", [-0.275 - b, 0, h], [ax, 0, 0.015]) for b in BEHIND_M for h in HEIGHT_M for ax in AIM_X_M]
        for name, pos, aim in poses:
            n += 1
            print(f"progress {n}/{total}", flush=True)
            r, report = ev.evaluate(pos, aim)
            row = {"name": name, **cp.table_coords(pos, aim), **{k: r[k] for k in ("faces_ok", "in_frame", "arm_blocked")},
                   **hand_metrics(ev, report), "pos": pos, "aim": aim}
            rows.append(row)
            if name != "sweep":
                crops.append(hand_crop(ev, pos, aim, report,
                                       f"{name}: face {row['face_h_px_min']:.0f} px tall, seen {row['view_deg_max']:.0f} deg off head-on"))
        grid = [r for r in rows if r["name"] == "sweep"]
        # best compromise: whole table in frame, all faces readable, no arm blocking, tallest hand faces
        good = [r for r in grid if r["in_frame"] == 144 and r["faces_ok"] == 34 and r["arm_blocked"] == 0]
        pick = max(good, key=lambda r: r["face_h_px_min"]) if good else None
        if pick:
            _, report = ev.evaluate(pick["pos"], pick["aim"])
            crops.append(hand_crop(ev, pick["pos"], pick["aim"], report,
                                   f"NEW PICK {pick['height_above_table_cm']:.0f} cm high, {pick['behind_robot_edge_cm']:.0f} cm behind: "
                                   f"face {pick['face_h_px_min']:.0f} px tall, {pick['view_deg_max']:.0f} deg"))
            ev.picture(pick["pos"], pick["aim"], report, OUT / f"{label[:2]}_pick_full.png",
                       f"{label} | pick: {pick['behind_robot_edge_cm']} cm behind, {pick['height_above_table_cm']} cm high, "
                       f"tilt {pick['tilt_down_deg']} | faces {pick['faces_ok']}/34 blocked {pick['arm_blocked']}")
        width = max(c.shape[1] for c in crops)
        sheet = np.vstack([cv2.copyMakeBorder(c, 0, 10, 0, width - c.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                           for c in crops])
        cv2.imwrite(str(OUT / f"{label[:2]}_hand_crops.png"), sheet)
        with open(OUT / f"{label[:2]}_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, [k for k in rows[0] if k not in ("pos", "aim")], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        summary[label] = {"named": [r for r in rows if r["name"] != "sweep"], "pick": pick}
        ev.renderer.close()
        ev.scene.close()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
