"""Composition and control of the pinned Menagerie SO-101 model."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .robot_appearance import apply_robot_appearance
from .scene import ROOT

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def attach_arms(root, count, overrides=None):
    spec = mujoco.MjSpec.from_string(ET.tostring(root).decode())
    cfg = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    overrides = overrides or {}
    camera_cfg = yaml.safe_load((ROOT / "configs/cameras.yaml").read_text())
    robot_assets = ROOT / "assets/robots/robotstudio_so101"
    for i in range(count):
        arm = mujoco.MjSpec.from_file(str(robot_assets / "so101.xml"))
        apply_robot_appearance(arm, robot_assets / "assets")
        frame = spec.worldbody.add_frame()
        # Separate lanes, each arm reaches forward along +x.
        side = "left" if i == 0 else "right"
        frame.pos = overrides.get("mounts", {}).get(side, cfg["mounts"][side])
        quaternions = {
            **cfg.get("base_quaternions", {}),
            **overrides.get("base_quaternions", {}),
        }
        frame.quat = quaternions.get(side, [1, 0, 0, 0])
        if side + "_wrist" in camera_cfg:
            wrist = arm.camera("wrist_cam")
            for key, value in camera_cfg[side + "_wrist"].items():
                setattr(wrist, key, value)
        spec.attach(arm, frame=frame, prefix=side + "_")
    return spec.compile()


class ArmController:
    def __init__(self, scene, side="left"):
        self.scene = scene
        self.model = scene.model
        self.data = scene.data
        self.side = side
        self.ids = np.array([self.model.joint(side + "_" + n).id for n in JOINTS])
        self.qadr = self.model.jnt_qposadr[self.ids]
        self.dadr = self.model.jnt_dofadr[self.ids]
        self.aids = np.array([self.model.actuator(side + "_" + n).id for n in JOINTS])
        self.limits = self.model.jnt_range[self.ids].copy()
        self.site = self.model.site(side + "_gripperframe").id
        self.scratch = mujoco.MjData(self.model)
        self.on_step = None

    def get_joint_positions(self):
        return self.data.qpos[self.qadr].copy()

    def get_end_effector_pose(self):
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[
            self.site
        ].reshape(3, 3).copy()

    def forward(self, q):
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.scratch)
        return self.scratch.site_xpos[self.site].copy(), self.scratch.site_xmat[
            self.site
        ].reshape(3, 3).copy()

    def validate(self, q):
        q = np.asarray(q, float)
        if (
            q.shape != (6,)
            or not np.all(np.isfinite(q))
            or np.any(q < self.limits[:, 0] - 1e-6)
            or np.any(q > self.limits[:, 1] + 1e-6)
        ):
            raise ValueError("Invalid SO-101 joint target or joint limit violation")
        return q

    def inverse(self, position, rotation=None, seed=None, tolerance=0.002):
        target = np.asarray(position, float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("Invalid position")
        q0 = (
            self.get_joint_positions()
            if seed is None
            else np.asarray(seed, float).copy()
        )
        self.scratch.qpos[:] = self.data.qpos
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)

        def residual(q):
            self.scratch.qpos[self.qadr[:5]] = q
            mujoco.mj_forward(self.model, self.scratch)
            pos = self.scratch.site_xpos[self.site]
            rot = self.scratch.site_xmat[self.site].reshape(3, 3)
            if rotation is None:
                return pos - target
            return np.r_[
                pos - target, 0.08 * Rotation.from_matrix(rot @ rotation.T).as_rotvec()
            ]

        def jac(q):
            residual(q)
            mujoco.mj_jacSite(self.model, self.scratch, jp, jr, self.site)
            return jp[:, self.dadr[:5]]

        best = None
        starts = [
            q0[:5],
            np.array([0, -0.6, 0.8, 0.9, 0]),
            np.array([0, 0.6, -0.8, -0.9, 0]),
        ]
        for start in starts:
            result = least_squares(
                residual,
                np.clip(start, self.limits[:5, 0] + 1e-7, self.limits[:5, 1] - 1e-7),
                jac=jac if rotation is None else "3-point",
                bounds=(self.limits[:5, 0], self.limits[:5, 1]),
                max_nfev=150,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            error = np.linalg.norm(residual(result.x))
            if best is None or error < best[0]:
                best = (error, result.x)
            if error < tolerance:
                break
        if best[0] > tolerance:
            raise ValueError(f"Unreachable pose, weighted residual {best[0]:.6f} m")
        q0[:5] = best[1]
        return self.validate(q0)

    def collision_free(self, start, target, samples=80):
        self.scratch.qpos[:] = self.data.qpos
        table = self.model.geom("table").id
        for t in np.linspace(0, 1, samples):
            self.scratch.qpos[self.qadr] = (
                np.asarray(start) * (1 - t) + np.asarray(target) * t
            )
            mujoco.mj_forward(self.model, self.scratch)
            for c in self.scratch.contact:
                n = []
                for g in (c.geom1, c.geom2):
                    n.append(
                        mujoco.mj_id2name(
                            self.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            self.model.geom_bodyid[g],
                        )
                        or ""
                    )
                cross = (n[0].startswith("left_") and n[1].startswith("right_")) or (
                    n[1].startswith("left_") and n[0].startswith("right_")
                )
                table_arm = (
                    c.geom1 == table and n[1].startswith(("left_", "right_"))
                ) or (c.geom2 == table and n[0].startswith(("left_", "right_")))
                if c.dist < -0.0005 and (cross or table_arm):
                    return False
        return True

    def move_joints(self, target_positions, duration=1.0):
        target = self.validate(target_positions)
        start = self.data.ctrl[self.aids].copy()
        if not self.collision_free(start, target):
            raise ValueError("Planned trajectory intersects table or other arm")
        n = max(1, round(duration / self.model.opt.timestep))
        for i in range(n):
            t = (i + 1) / n
            blend = t * t * (3 - 2 * t)
            self.data.ctrl[self.aids] = start + blend * (target - start)
            mujoco.mj_step(self.model, self.data)
            if self.on_step:
                self.on_step()

    def move_to_pose(self, position, rotation=None, duration=1.0):
        q = self.inverse(position, rotation)
        self.move_joints(q, duration)
        return np.linalg.norm(self.get_end_effector_pose()[0] - position)

    def open_gripper(self):
        q = self.data.ctrl[self.aids].copy()
        q[-1] = 1.2
        self.move_joints(q, 0.5)

    def close_gripper(self):
        q = self.data.ctrl[self.aids].copy()
        q[-1] = -0.15
        self.move_joints(q, 0.7)
