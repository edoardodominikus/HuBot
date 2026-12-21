"""Read only table geometry. No controller, device or detector dependencies."""

import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from scripts import stack_height
from scripts.commission_table import ROOT, digest
from scripts.connected_wall import TABLE_SHEET
from scripts.d435i_preview import DEPTH_SIZE, RGB_SIZE
from scripts.d435i_table_pose import estimate
from scripts.real_arm_model import (
    ARM,
    ARM_FILES,
    CPR,
    JAW_TIP,
    RANGE_MARGIN,
    WS,
    RealArmModel,
    calibrated_map,
)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def camera(K, dist, size, rotation, origin):
    """OpenCV optical axes as columns in table coordinates. Frustum depth is a display length."""
    w, h = size
    uv = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    rays = cv2.undistortPoints(uv[:, None, :], K, dist).reshape(-1, 2)
    far = origin + np.c_[rays, np.ones(4)] @ rotation.T * 110
    return dict(
        K=K.tolist(),
        distortion=dist.ravel().tolist(),
        size_px=size,
        rotation=rotation.tolist(),
        origin_mm=origin.tolist(),
        frustum_mm=far.tolist(),
    )


def cameras(check, reg):
    rgb = camera(reg.K, check.s.D, RGB_SIZE, reg.R.T, reg.eye)
    depth = camera(
        check.K, np.zeros(5), DEPTH_SIZE, reg.R.T @ check.R, reg.eye + reg.R.T @ check.t
    )
    return dict(rgb=rgb, depth=depth)


def references(cells, reg):
    return {k: [*reg.printed(p).round(2).tolist(), d, w] for k, p, w, d in cells}


def marker(survey, reg, rgb):
    """Residuals against the frame itself, never substitute corners cached during registration."""
    pred = reg.project(stack_height.MARKER_MM)
    try:
        observation, _ = estimate(
            [rgb],
            survey.raw["marker_black_width_mm"],
            survey.K,
            survey.D,
            offline=True,
            printed=survey.raw.get("printed_grid", False),
        )
        measured = np.asarray(observation["marker_corners_px"])
    except RuntimeError:
        measured = None
    result = dict(
        table_mm=stack_height.MARKER_MM.tolist(),
        predicted_px=pred.tolist(),
        measured_px=None,
        rms_px=None,
    )
    if measured is not None:
        result.update(
            measured_px=measured.tolist(),
            measured_mm=reg.table(measured).tolist(),
            rms_px=float(np.sqrt(np.mean(np.sum((pred - measured) ** 2, axis=1)))),
            survey_rms_px=float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (survey.project(stack_height.MARKER_MM) - measured) ** 2,
                            axis=1,
                        )
                    )
                )
            ),
        )
    return result


def raw_cloud(check, reg, depth, step=5):
    if depth.dtype != np.uint16 or depth.shape != (480, 848):
        raise ValueError("Expected native 848 × 480 Z16")
    v, u = np.nonzero(depth[::step, ::step])
    v, u = v * step, u * step
    z = depth[v, u] * check.scale
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(check.K).T
    rgb = (rays * z[:, None]) @ check.R.T + check.t
    return (rgb - reg.tvec) @ reg.R


def height_cloud(reg, heights, step=8):
    if heights.shape != (720, 1280):
        raise ValueError("Expected RGB aligned heights")
    z = heights[::step, ::step]
    v, u = np.nonzero(np.isfinite(z))
    rays = (
        np.column_stack((u * step, v * step, np.ones(len(u))))
        @ np.linalg.inv(reg.K).T
        @ reg.R
    )
    t = (z[v, u] - reg.eye[2]) / rays[:, 2]
    return reg.eye + rays[t > 0] * t[t > 0, None]


def encode_clouds(check, reg, depth, maps):
    """Little endian XYZ float32, mm. The index counts points, not bytes."""
    clouds = {}
    if depth is not None:
        clouds["depth"] = raw_cloud(check, reg, depth)
    for name in ("moge", "fused"):
        if maps.get(name) is not None:
            clouds[name] = height_cloud(reg, maps[name])
    sizes, buf = {}, bytearray()
    for key, xyz in clouds.items():
        points = xyz[
            (np.abs(xyz[:, :2]) <= 275).all(1) & (xyz[:, 2] >= -25) & (xyz[:, 2] < 500)
        ]
        sizes[key] = len(points)
        buf.extend(points.astype("<f4").tobytes())
    return sizes, bytes(buf)


class Calibration:
    """Own private MuJoCo scratch data. Never borrow the controller's model or fall back to a legacy map."""

    def __init__(self, check, factory, *, replay_profiles=None):
        self.replay_profiles = replay_profiles or {}
        self.paths, self.files, self.models, self.arms, self.errors = {}, {}, {}, {}, {}
        self.cells = stack_height._cells()
        self.track("pose", check.s.path)
        self.track("factory", factory)
        if (
            self.hash("pose") != check.s.version
            or self.hash("factory") != check.registration
        ):
            raise ValueError(
                "Survey or factory profile changed since dashboard startup"
            )
        self.track("routing", ROOT / "configs/stand_setup.json")
        self.routing = json.loads(self.paths["routing"].read_text())
        self.track("sheet", ROOT / "HUBOT_MARKS.csv")
        self.track("mjcf", ROOT / "assets/robots/robotstudio_so101/so101.xml")
        for side in ARM_FILES:
            try:
                self.load_arm(side)
            except (
                KeyError,
                TypeError,
                ValueError,
                OSError,
                RuntimeError,
                yaml.YAMLError,
            ) as exc:
                self.errors[side] = str(exc)
        self.info = dict(
            files=self.files,
            arms=self.arms,
            unavailable=self.errors,
            sheet=TABLE_SHEET,
            cells_sha256=fingerprint(
                [(k, p.tolist(), w, d) for k, p, w, d in self.cells]
            ),
            routing={s: self.routing[s + "_wrist_camera"] for s in ARM_FILES},
            camera=check.s.raw,
            factory=json.loads(Path(factory).read_text()),
            tcp_offset_mm=(1000 * JAW_TIP).tolist(),
            counts_per_turn=round(CPR * 2 * np.pi),
            independent_tcp_error_mm=None,
            motion_approval=False,
        )
        # Copying pose.json into a recording changes the path and mtime, not its calibration.
        self.version = fingerprint(
            dict(self.info, files={k: v["sha256"] for k, v in self.files.items()})
        )
        self.stats = {k: self.stat(p) for k, p in self.paths.items()}

    @staticmethod
    def stat(p):
        s = p.stat()
        return s.st_mtime_ns, s.st_size, s.st_ino

    def verify(self):
        for k, p in self.paths.items():
            if self.stat(p) != self.stats[k]:
                raise ValueError(
                    f"Calibration input changed: {p.name}. Recheck hardware and restart the preview."
                )

    def track(self, key, path):
        path = Path(path)
        self.files[key] = dict(
            path=str(path), sha256=digest(path), mtime_ns=path.stat().st_mtime_ns
        )
        self.paths[key] = path
        return path

    def hash(self, key):
        return self.files[key]["sha256"]

    def load_arm(self, side):
        _, lens, motion, _ = ARM_FILES[side]
        path = calibrated_map(side)
        if not path:
            raise ValueError("Installed map missing or servo hash mismatch")
        cfg = yaml.safe_load(self.track(side + "_map", path).read_text())
        servo = self.track(
            side + "_servo", WS / f"configs/calibration/so101_{side}.json"
        )
        motors = json.loads(servo.read_text())
        profile_path = self.replay_profiles.get(side, WS / motion)
        profile = json.loads(self.track(side + "_motion", profile_path).read_text())
        hardware = json.loads(
            self.track(
                side + "_hardware", (WS / motion).with_name("hardware.json")
            ).read_text()
        )
        wrist = json.loads(self.track(side + "_lens", ROOT / lens).read_text())
        if (
            not cfg["fit"].get("installed")
            or not cfg["base_fitted"]
            or self.hash(side + "_servo") != cfg["servo_calibration_sha256"]
            or (ROOT / cfg["servo_calibration"]).resolve() != servo.resolve()
            or (ROOT / cfg["wrist_intrinsics"]).resolve() != (ROOT / lens).resolve()
            or hardware["robot_id"] != "so101_" + side
            or wrist["image_size_px"] != [1280, 720]
        ):
            raise ValueError("Incompatible arm, lens or motor calibration")
        model = RealArmModel(arm=side)
        if model.calibration_file != str(path):
            raise ValueError("Controller and twin map selection disagree")
        joints = {}
        for n in (*ARM, "gripper"):
            j, m = cfg["joints"][n], motors[n]
            if (
                j["sign"] not in (-1, 1)
                or hardware["motors"][n] != m["id"]
                or any(j[k] != m[k] for k in ("range_min", "range_max"))
            ):
                raise ValueError(f"{n} map and servo disagree")
            joints[n] = dict(
                **m,
                sign=j["sign"],
                raw_at_zero=j["raw_at_zero"],
                model_axis=model.m.joint(n).axis.tolist(),
                reviewed_range=profile["validated_ranges_raw"][n],
                margin_raw=RANGE_MARGIN if n in ARM else None,
            )
        self.arms[side] = dict(
            fit=cfg["fit"],
            base_mm=(model.base * 1000).tolist(),
            mount=cfg["wrist_camera_mount"],
            lens=wrist,
            joints=joints,
            robot=hardware["robot_id"],
            port=hardware["port"],
        )
        self.models[side] = model

    def pose(self, side, raw, *, allow_missing_jaw=False):
        # FK and geometry extraction share mutable MuJoCo scratch data.
        with self.models[side]._lock:
            return self._pose(side, raw, allow_missing_jaw)

    def _pose(self, side, raw, allow_missing_jaw):
        model = self.models[side]
        partial = allow_missing_jaw and set(raw) == set(ARM)
        names = ARM if partial else (*ARM, "gripper")
        if any(type(raw.get(n)) is not int or not 0 <= raw[n] < 4096 for n in names):
            raise ValueError("Need six encoder counts")
        q = model.q(raw)
        if partial:
            fixed, moving = model.tip(q), None
        else:
            fixed, moving = model.jaw_tips(q, raw["gripper"])
        rot, pos = model.camera(q)
        wrist = camera(
            model.K,
            model.dist,
            self.arms[side]["lens"]["image_size_px"],
            rot,
            pos * 1000,
        )
        m, d = model.m, model.d
        d.qpos[model.qadr] = q
        d.qpos[m.joint("gripper").qposadr[0]] = (
            0
            if partial
            else model.gripper_sign * (raw["gripper"] - model.gripper_zero) / CPR
        )
        mujoco.mj_fwdPosition(m, d)

        def xyz(p):
            return ((p + model.base) * 1000).round(4).tolist()

        joints = {}
        for name in names:
            j = m.joint(name)
            lo, hi = self.arms[side]["joints"][name]["reviewed_range"]
            joints[name] = dict(
                raw=raw[name],
                rad=float(d.qpos[j.qposadr[0]]),
                anchor_mm=xyz(d.xanchor[j.id]),
                axis=d.xaxis[j.id].tolist(),
                rotation=d.xmat[j.bodyid[0]].reshape(3, 3).tolist(),
                limit_distance_raw=min(raw[name] - lo, hi - raw[name]),
            )
        boxes = []
        for i in range(m.ngeom):
            geom = m.geom(i)
            if partial and geom.bodyid[0] == m.joint("gripper").bodyid[0]:
                continue
            if geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX and (
                geom.contype[0] or geom.conaffinity[0]
            ):
                boxes.append(
                    dict(
                        link=m.body(geom.bodyid[0]).name,
                        center=xyz(d.geom_xpos[i]),
                        size=(geom.size * 2000).tolist(),
                        rotation=d.geom_xmat[i].reshape(3, 3).tolist(),
                    )
                )
        return dict(
            joints=joints,
            boxes=boxes,
            wrist=wrist,
            tcp_mm=(fixed * 1000).tolist(),
            rotation=d.xmat[model.gripper].reshape(3, 3).tolist(),
            approach=model.finger_dir(q).tolist(),
            moving_tip_mm=None if partial else (moving * 1000).tolist(),
            tip_gap_mm=None
            if partial
            else float(np.linalg.norm(fixed - moving) * 1000),
            independently_observed_tcp_mm=None,
        )


def residual(pose, xyz, rotation=None):
    point = np.array(xyz, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Invalid table coordinates")
    delta = point - pose["tcp_mm"]
    angle = None
    if rotation is not None:
        r = np.asarray(rotation, float)
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1)
        ):
            raise ValueError("Invalid surveyed gripper rotation")
        angle = float(
            np.degrees(
                np.arccos(np.clip((np.trace(r.T @ pose["rotation"]) - 1) / 2, -1, 1))
            )
        )
    return dict(
        observed_mm=point.tolist(),
        fk_mm=pose["tcp_mm"],
        delta_mm=delta.tolist(),
        distance_mm=float(np.linalg.norm(delta)),
        orientation_deg=angle,
        observed_rotation=r.tolist() if rotation is not None else None,
    )
