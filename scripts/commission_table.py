"""Offline D435i and base survey. Never activate or edit a calibration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.d435i_table_pose import TABLE_TO_MARKER, estimate

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Survey:
    def __init__(self, path):
        self.path = Path(path)
        self.version = digest(path)
        j = self.raw = json.loads(self.path.read_text())
        if (
            j["marker_id"] != 0
            or j["marker_black_width_mm"] != 96
            or j["rgb_size_px"] != [1280, 720]
            or j["marker_dictionary"] != "DICT_4X4_50"
        ):
            raise ValueError("Expected marker 0, 96 mm and 1280 by 720 RGB")
        self.K = np.array(j["camera_matrix"], float)
        self.D = np.array(j["distortion_coefficients"], float)
        self.R = np.array(j["marker_to_camera_rotation"]) @ TABLE_TO_MARKER
        self.t = np.array(j["marker_to_camera_translation_m"]) * 1000
        self.eye = -self.R.T @ self.t
        if (
            not np.isfinite(self.eye).all()
            or self.eye[2] <= 0
            or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6)
        ):
            raise ValueError("Invalid optical transform")

    def project(self, xyz):
        return cv2.projectPoints(
            np.array(xyz, float), cv2.Rodrigues(self.R)[0], self.t, self.K, self.D
        )[0].reshape(-1, 2)

    def plane(self, uv, z=14):
        rays = cv2.undistortPoints(
            np.array(uv, float).reshape(-1, 1, 2), self.K, self.D
        ).reshape(-1, 2)
        rays = np.c_[rays, np.ones(len(rays))] @ self.R
        if np.any(rays[:, 2] >= -1e-6):
            raise ValueError("No forward table intersection")
        return self.eye + rays * ((z - self.eye[2]) / rays[:, 2:])

    def rack(self):
        return self.project([[-111, y, 15.2] for y in range(-184, 185, 23)])


def transform(rot, pos):
    a = np.eye(4)
    a[:3, :3] = rot
    a[:3, 3] = pos
    return a


def error_summary(values):
    d = np.asarray(values)
    if not d.size:
        return None
    norms = np.linalg.norm(d, axis=1)
    return dict(
        n=len(d),
        bias_mm=d.mean(axis=0).tolist(),
        rmse_mm=float(np.sqrt(np.mean(norms**2))),
        max_mm=float(max(norms)),
    )


def checkpoints(s, path):
    result = {}
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            target = np.array([float(row[k]) for k in ("x", "y", "z")])
            point = s.plane([[float(row["u"]), float(row["v"])]], target[2])[0]

            def add(k, d):
                if not np.isfinite(d).all():
                    raise ValueError("Nonfinite survey")
                result.setdefault(k, []).append(d)

            add("optical_xy", point[:2] - target[:2])
            add("with_old_offset_xy", point[:2] + [26, -1.3] - target[:2])
            for side in ("left", "right"):
                if row.get(side + "_x"):
                    measured = np.array(
                        [float(row[side + "_" + axis]) for axis in "xyz"]
                    )
                    add(side + "_position", measured - target)
                    add(side + "_minus_camera_xy", measured[:2] - point[:2])
    return {k: error_summary(v) for k, v in result.items()}


def survey(s, reference):
    from demos.player_cameras import PlayerCameras
    from scripts.real_arm_model import RealArmModel

    frame = cv2.imread(str(s.path.with_name("rgb.png")))
    if frame is None:
        raise ValueError("Need the matching raw rgb.png")
    check, _ = estimate([frame], 96, s.K, s.D, offline=True,
                        printed=s.raw.get("printed_grid", False))
    arms = {}
    c = PlayerCameras(profile="symmetric")
    try:
        import mujoco

        m, d = c.scene.model, c.scene.data
        mujoco.mj_forward(m, d)
        for side in ("left", "right"):
            arm = RealArmModel(arm=side)
            pos, rot = arm.gripper_pose(np.zeros(5))
            R, p = arm.camera(np.zeros(5))
            b = d.body(side + "_base")
            nominal = transform(b.xmat.reshape(3, 3), 1000 * b.xpos)
            anchor = d.xanchor[m.joint(side + "_shoulder_pan").id] * 1000
            idx = m.body(side + "_base")
            verts = []
            for i in range(idx.geomadr.item(), idx.geomadr.item() + idx.geomnum.item()):
                mesh = m.mesh(m.geom_dataid[i])
                if mesh.name.endswith("base_so101_v2"):
                    first = mesh.vertadr.item()
                    verts = (
                        m.mesh_vert[first : first + mesh.vertnum.item()]
                        @ d.geom_xmat[i].reshape(3, 3).T
                        + d.geom_xpos[i]
                    )
            widths = (np.asarray(verts)[:, 1] * 1000 - anchor[1]) * (
                1 if side == "left" else -1
            )
            arms[side] = dict(
                nominal_table_from_base=nominal.tolist(),
                nominal_base_from_table=np.linalg.inv(nominal).tolist(),
                pan_axis_anchor_mm=anchor.tolist(),
                old_base_mm=(1000 * arm.base).tolist(),
                nominal_change_mm=(nominal[:3, 3] - 1000 * arm.base).tolist(),
                outside_flange_to_axis_mm=float(max(widths)),
                inside_flange_to_axis_mm=float(-min(widths)),
                historical_gripper_from_wrist=transform(
                    rot.T @ R, 1000 * rot.T @ (p - pos)
                ).tolist(),
            )
    finally:
        c.scene.close()
    corners = np.array([[275, 275, 0], [275, -275, 0], [-275, 275, 0], [-275, -275, 0]])
    projected = s.project(corners)
    edges = []
    lines = cv2.createLineSegmentDetector().detect(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    )[0]
    for line in [] if lines is None else lines.reshape(-1, 4):
        if np.linalg.norm(line[:2] - line[2:]) < 75:
            continue
        world = s.plane(line.reshape(2, 2), 0)
        for name, axis, edge in [
            ("far", 0, 275),
            ("near", 0, -275),
            ("left", 1, 275),
            ("right", 1, -275),
        ]:
            delta = world[:, axis] - edge
            if max(abs(delta)) < 10 and max(abs(world[:, 1 - axis])) < 290:
                edges.append(
                    dict(
                        edge=name, pixels=line.tolist(), signed_error_mm=delta.tolist()
                    )
                )
    return dict(
        units="millimetres, column vectors",
        verified=False,
        reference=reference,
        calibration=s.version,
        source=str(s.path),
        table_from_rgb=transform(s.R.T, s.eye).tolist(),
        optical_axis_hit_mm=s.plane([s.K[:2, 2]], 0)[0].tolist(),
        raw_frame_xyz_mm=(
            np.array(check["camera_position_in_table_m"]) * 1000
        ).tolist(),
        projected_corners_px=projected.tolist(),
        edge_candidates=edges,
        arms=arms,
        warning="Nominal transforms assume 90 mm to pan centerline and flush bases. Historical wrist fits and offsets require independent checks. No activation.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pose", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--points", type=Path)
    ap.add_argument("--reference", default="unconfirmed")
    a = ap.parse_args()
    s = Survey(a.pose)
    report = survey(s, a.reference)
    if a.points:
        report["checkpoints"] = checkpoints(s, a.points)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(a.output, report["edge_candidates"])
