"""Where to put the D435i for YOLO photos: sweep camera positions in MuJoCo.

Scene: the realistic wall ring (outputs/yolo_table_layout/tile_positions_ring_cm.csv)
on the 55 cm LACK, both SO-101s folded in the real `rest_folded` pose (left arm raw
counts from so101_workspace/configs/poses.json, right arm mirrored). The camera is
the D435i colour camera (1280 x 720, 42 deg vertical field of view), centred behind
the robot edge, swept over distance behind the edge, height above the tabletop and
aim point. The old tripod model is hidden so it cannot block a moved camera.

For every camera pose it scores:
  faces_ok      readable faces (robot hand, discards, flowers: 34) with >= 80 % of
                the face visible in the image
  in_frame      tiles (of 144) whose whole box projects inside the image
  arm_blocked   tiles that lose > 20 % of their visible pixels when the arms are put back
  min_face_px   side length (sqrt of pixel area) of the smallest readable face seen

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 PYTHONPATH=src:. python -m demos.camera_placement
"""

import os
import csv
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demos.lack_taiwanese import taiwanese_fixture
from demos.left_arm_round import left_settings
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import ROOT, Scene

sys.path.insert(0, str(ROOT / "scripts"))
from real_arm_model import RealArmModel  # noqa: E402

OUT = ROOT / "outputs/camera_placement"
RING = ROOT / "outputs/yolo_table_layout/tile_positions_ring_cm.csv"
POSES = Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware")) / "configs/poses.json"
W, H, FOVY = 1280, 720, 42.0
HALF = 0.275
READABLE = ("robot_hand", "discard", "flower")

BEHIND_M = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]       # camera distance behind the robot edge
HEIGHT_M = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]  # lens height above the tabletop
AIM_X_M = [-0.05, 0.0, 0.05, 0.10]                    # aim point on the table centre line
CURRENT = {"name": "current (sim rig)", "pos": [-0.49, 0.0, 0.38], "aim": [-0.02, 0.0, 0.015]}


def ring_fixture(table_width=0.55, arm_spacing=None, table_height=None):
    """Sim fixture with walls, discards and flowers moved to the ring layout.

    table_width: size along the robot edge (m). Side opponents' hands move out so they stay
    2.5 cm in from the side edges. arm_spacing: distance between the two arm bases (m).
    """
    cfg = taiwanese_fixture(left_settings())
    half_w = table_width / 2
    cfg["table_size"][1] = table_width
    if table_height:
        cfg["table_height"] = table_height
    if arm_spacing is not None:
        dy = arm_spacing / 2 - cfg["robot"]["mounts"]["left"][1]
        cfg["robot"]["mounts"]["left"][1] += dy
        cfg["robot"]["mounts"]["right"][1] -= dy
        for part in cfg["mount_preview"]:
            part["pos"][1] += dy if part["pos"][1] > 0 else -dy
    rows = list(csv.DictReader(open(RING)))
    placements = cfg["player_placements"]
    assert len(rows) == len(placements)

    def long_axis_x(p):
        R = Rotation.from_quat(np.roll(p["pose"][3:], -1)).as_matrix()
        return abs(R[0, 1]) > 0.9

    walls = [p for p in placements if p["zone"] == "wall"]
    quat_x = next(p for p in walls if long_axis_x(p))["pose"][3:]
    quat_y = next(p for p in walls if not long_axis_x(p))["pose"][3:]
    for r, p in zip(rows, placements):
        assert r["tile"] == p["tile_type"] and r["zone"] == p["zone"]
        x = float(r["from_robot_edge_cm"]) / 100 - HALF
        y = float(r["from_right_edge_cm"]) / 100 - HALF
        if r["zone"] == "other_hand" and r["owner"] in ("left side", "right side"):
            y = np.sign(y) * (half_w - 0.025)
        pose = list(p["pose"])
        pose[0], pose[1] = x, y
        if p["zone"] == "wall":
            pose[3:] = quat_x if r["wall"] in ("near", "far") else quat_y
        p["pose"] = pose
    cfg["tile_poses"] = [p["pose"] for p in placements]
    return cfg


def folded_q():
    raw = json.loads(POSES.read_text())["rest_folded"]["raw"]
    q = RealArmModel(arm="left").q(raw)
    return np.r_[q, 0.0]


def look(model, cam_id, pos, aim):
    pos, aim = np.asarray(pos, float), np.asarray(aim, float)
    back = pos - aim
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, up, back]).ravel())
    model.cam_pos[cam_id], model.cam_quat[cam_id], model.cam_fovy[cam_id] = pos, quat, FOVY


def project(model, data, cam_id, pts):
    """World points -> pixel (u, v) and depth along the view direction."""
    R = data.cam_xmat[cam_id].reshape(3, 3)
    local = (pts - data.cam_xpos[cam_id]) @ R
    z = -local[:, 2]
    f = 0.5 * H / np.tan(np.radians(FOVY) / 2)
    u = W / 2 + f * local[:, 0] / z
    v = H / 2 - f * local[:, 1] / z
    return np.c_[u, v], z


class Evaluator:
    def __init__(self, **table):
        cfg = ring_fixture(**table)
        cfg["offscreen_size"] = [W, H]
        self.scene = Scene(cfg, arms=2)
        self.m, self.d = self.scene.model, self.scene.data
        self.cfg = cfg
        q = folded_q()
        for side, sign in (("left", 1), ("right", -1)):
            arm = ArmController(self.scene, side)
            qs = q.copy()
            qs[0] *= sign
            self.d.qpos[arm.qadr] = qs
        # arm root bodies (to hide them) and the old tripod model
        self.arm_roots = set()
        for j in range(self.m.njnt):
            name = self.m.joint(j).name
            if name.startswith(("left", "right")) or "/" in name:
                b = self.m.jnt_bodyid[j]
                while self.m.body_parentid[b] != 0:
                    b = self.m.body_parentid[b]
                self.arm_roots.add(b)
        self.arm_roots.discard(0)
        tile_bodies = {self.m.body(f"tile_{i}").id for i in range(cfg["count"])}
        self.arm_roots -= tile_bodies
        for g in range(self.m.ngeom):
            if self.m.geom(g).name.startswith(("d435i_", "benro_")):
                self.m.geom_pos[g] = [0, 0, -50]
        self.cam = self.m.camera("rgbd").id
        mujoco.mj_forward(self.m, self.d)
        self.m.vis.quality.offsamples = 0   # MSAA blends segmentation ids at edges
        self.renderer = mujoco.Renderer(self.m, height=H, width=W)
        hw, hl, hh = np.array(cfg["tile_size"]) / 2
        self.face_local = np.array([[x * hw * 0.98, y * hl * 0.98, hh + 2e-4]
                                    for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
        self.box_local = np.array([[x * hw, y * hl, z * hh] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        self.geom_body = self.m.geom_bodyid
        self.tile_of_body = {self.m.body(f"tile_{i}").id: i for i in range(cfg["count"])}
        self.face_geom = {i: self.m.geom(f"tile_{i}_face").id for i in range(cfg["count"])}
        self.tile_geoms = {i: [g for g in range(self.m.ngeom) if self.geom_body[g] == self.m.body(f"tile_{i}").id]
                           for i in range(cfg["count"])}
        self.readable = [i for i, p in enumerate(cfg["player_placements"]) if p["zone"] in READABLE]

    def _segment(self):
        self.renderer.update_scene(self.d, camera=self.cam)
        self.renderer.enable_segmentation_rendering()
        try:
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()

    def _tile_pixels(self, seg):
        geom = seg[:, :, 0]
        ok = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & (geom >= 0)
        bodies = self.geom_body[geom[ok]]
        counts = np.zeros(self.cfg["count"], int)
        for b, n in zip(*np.unique(bodies, return_counts=True)):
            if b in self.tile_of_body:
                counts[self.tile_of_body[b]] = n
        return counts

    def _set_arms(self, present):
        for b in self.arm_roots:
            self.m.body_pos[b][2] += 0 if present else -50
        mujoco.mj_forward(self.m, self.d)

    def evaluate(self, pos, aim):
        look(self.m, self.cam, pos, aim)
        self._set_arms(False)
        bare = self._tile_pixels(self._segment())
        for b in self.arm_roots:
            self.m.body_pos[b][2] += 50
        mujoco.mj_forward(self.m, self.d)
        seg = self._segment()
        with_arms = self._tile_pixels(seg)
        blocked = [i for i in range(self.cfg["count"]) if bare[i] > 30 and with_arms[i] < 0.8 * bare[i]]

        valid = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[:, :, 0] >= 0)
        body_img = np.where(valid, self.geom_body[np.clip(seg[:, :, 0], 0, None)], -1)
        faces_ok, sizes, face_report = 0, [], {}
        for i in self.readable:
            body = self.d.body(f"tile_{i}")
            R = body.xmat.reshape(3, 3)
            uv, z = project(self.m, self.d, self.cam, self.face_local @ R.T + body.xpos)
            facing = float(R[:, 2] @ (self.d.cam_xpos[self.cam] - body.xpos)) > 0
            frac, seen = 0.0, 0
            if np.all(z > 0) and facing:
                # the face decal sits under the rounded shell, so count any pixel of this
                # tile inside the face outline (crop to the outline's bounding box)
                x0, y0 = np.floor(uv.min(0)).astype(int)
                x1, y1 = np.ceil(uv.max(0)).astype(int) + 1
                cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
                mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillConvexPoly(mask, np.rint(uv - [x0, y0]).astype(np.int32), 1)
                area = int(mask.sum())
                if cx1 > cx0 and cy1 > cy0:
                    crop = mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(bool)
                    seen = int((body_img[cy0:cy1, cx0:cx1][crop] == body.id).sum())
                frac = seen / max(area, 1)
            face_report[i] = (frac, uv)
            if frac >= 0.8:
                faces_ok += 1
                sizes.append(np.sqrt(seen))
        in_frame = 0
        for i in range(self.cfg["count"]):
            body = self.d.body(f"tile_{i}")
            uv, z = project(self.m, self.d, self.cam, self.box_local @ body.xmat.reshape(3, 3).T + body.xpos)
            in_frame += bool(np.all(z > 0) and np.all((uv >= 0) & (uv < [W, H])))
        return {
            "faces_ok": faces_ok, "faces_total": len(self.readable), "in_frame": in_frame,
            "arm_blocked": len(blocked), "blocked_tiles": blocked,
            "min_face_px": round(float(min(sizes)) if sizes else 0.0, 1),
        }, face_report

    def picture(self, pos, aim, report, path, title):
        look(self.m, self.cam, pos, aim)
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera=self.cam)
        img = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        for i, (frac, uv) in report.items():
            color = (0, 200, 0) if frac >= 0.8 else (0, 0, 255)
            cv2.polylines(img, [np.rint(uv).astype(np.int32)], True, color, 2)
        cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
        cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imwrite(str(path), img)


def table_coords(pos, aim):
    """Camera pose in the layout plan's units (cm from the near right corner)."""
    behind = -(pos[0] + HALF) * 100
    horiz = aim[0] - pos[0]
    tilt = np.degrees(np.arctan2(pos[2] - aim[2], horiz))
    return {"behind_robot_edge_cm": round(behind, 1), "B_cm": round((pos[1] + HALF) * 100, 1),
            "height_above_table_cm": round(pos[2] * 100, 1),
            "aim_A_cm": round((aim[0] + HALF) * 100, 1), "tilt_down_deg": round(float(tilt), 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = Evaluator()
    results = []
    cur, cur_report = ev.evaluate(CURRENT["pos"], CURRENT["aim"])
    results.append({"name": CURRENT["name"], **table_coords(CURRENT["pos"], CURRENT["aim"]), **cur,
                    "pos": CURRENT["pos"], "aim": CURRENT["aim"]})
    total = len(BEHIND_M) * len(HEIGHT_M) * len(AIM_X_M)
    n = 0
    for behind in BEHIND_M:
        for h in HEIGHT_M:
            for ax in AIM_X_M:
                n += 1
                print(f"progress {n}/{total}", flush=True)
                pos, aim = [-HALF - behind, 0.0, h], [ax, 0.0, 0.015]
                r, _ = ev.evaluate(pos, aim)
                results.append({"name": "sweep", **table_coords(pos, aim), **r, "pos": pos, "aim": aim})

    sweep = [r for r in results if r["name"] == "sweep"]
    full = [r for r in sweep if r["in_frame"] == 144]
    pool = full or sweep
    best = max(pool, key=lambda r: (r["faces_ok"], -r["arm_blocked"], r["min_face_px"], -r["height_above_table_cm"]))
    # lowest tripod that still sees every readable face with every tile in frame and no arm blocking
    clean = [r for r in full if r["faces_ok"] == r["faces_total"] and r["arm_blocked"] == 0]
    lowest = min(clean, key=lambda r: (r["height_above_table_cm"], -r["min_face_px"])) if clean else None

    keys = ["name", "behind_robot_edge_cm", "B_cm", "height_above_table_cm", "aim_A_cm", "tilt_down_deg",
            "faces_ok", "faces_total", "in_frame", "arm_blocked", "min_face_px"]
    with open(OUT / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    picks = {"current": results[0], "best": best, "lowest_clean": lowest}
    (OUT / "summary.json").write_text(json.dumps(picks, indent=1))
    for key, r in picks.items():
        if r is None:
            continue
        rep = ev.evaluate(r["pos"], r["aim"])[1]
        title = (f"{key}: {r['behind_robot_edge_cm']} cm behind edge, {r['height_above_table_cm']} cm high, "
                 f"tilt {r['tilt_down_deg']} deg | faces {r['faces_ok']}/{r['faces_total']} "
                 f"arm-blocked {r['arm_blocked']} in-frame {r['in_frame']}/144")
        ev.picture(r["pos"], r["aim"], rep, OUT / f"{key}.png", title)
        print(title)
    ev.renderer.close()
    ev.scene.close()


if __name__ == "__main__":
    main()
