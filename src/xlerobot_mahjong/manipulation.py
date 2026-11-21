"""Physical contact pick and place with explicit, measured success criteria."""

from dataclasses import dataclass

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .robot import ArmController
from .scene import ROOT


@dataclass
class TileState:
    # identity is the unique physical instance, tile_type is the Mahjong face.
    identity: int
    position: np.ndarray
    quaternion: np.ndarray
    tile_type: str | None = None


class OraclePerception:
    def __init__(self, scene):
        self.scene = scene

    def observe(self):
        types = self.scene.config.get(
            "tile_identities", [None] * self.scene.config["count"]
        )
        return [
            TileState(
                i, self.scene.tile_pose(i)[:3], self.scene.tile_pose(i)[3:], types[i]
            )
            for i in range(self.scene.config["count"])
        ]


class RealSO101Backend:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Physical SO-101 transport, calibration and safety require hardware integration"
        )


class MujocoRobotBackend:
    def __init__(self, scene, side="left"):
        self.scene = scene
        self.arm = ArmController(scene, side)
        self.side = side
        self.config = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
        self.config.update(scene.config.get("robot") or {})
        self.record_frame = None
        self.max_height = 0.0
        self.bilateral_steps = 0
        self.forbidden_steps = 0
        self.limit_violations = 0
        self.active_tile = None
        self.arm.on_step = self._step

    def _step(self):
        s = self.scene
        if self.active_tile is not None:
            self.max_height = max(self.max_height, s.tile_pose(self.active_tile)[2])
            tile = s.model.geom(f"tile_{self.active_tile}_collision").id
            fixed = moving = False
            for c in s.data.contact:
                other = (
                    c.geom2 if c.geom1 == tile else c.geom1 if c.geom2 == tile else None
                )
                if other is not None:
                    name = (
                        mujoco.mj_id2name(
                            s.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            s.model.geom_bodyid[other],
                        )
                        or ""
                    )
                    fixed |= name == self.side + "_gripper"
                    moving |= name == self.side + "_moving_jaw_so101_v1"
            self.bilateral_steps += int(fixed and moving)
        for c in s.data.contact:
            b1 = s.model.geom_bodyid[c.geom1]
            b2 = s.model.geom_bodyid[c.geom2]
            n1 = mujoco.mj_id2name(s.model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
            n2 = mujoco.mj_id2name(s.model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
            cross = (n1.startswith("left_") and n2.startswith("right_")) or (
                n2.startswith("left_") and n1.startswith("right_")
            )
            table_arm = (
                c.geom1 == s.model.geom("table").id
                and n2.startswith(("left_", "right_"))
            ) or (
                c.geom2 == s.model.geom("table").id
                and n1.startswith(("left_", "right_"))
            )
            if c.dist < -0.0005 and (cross or table_arm):
                self.forbidden_steps += 1
                break
        q = self.arm.get_joint_positions()
        self.limit_violations += int(
            np.any(q < self.arm.limits[:, 0] - 0.01)
            or np.any(q > self.arm.limits[:, 1] + 0.01)
        )
        if self.record_frame:
            self.record_frame()

    def grasp_pose(self, position, half_width=None):
        # SO-101 has five pose DOFs. Choose the available radial top-down orientation.
        base = self.scene.data.body(self.side + "_base").xpos
        delta = np.asarray(position)[:2] - base[:2]
        phi = np.arctan2(delta[1], delta[0])
        radial = np.array([np.cos(phi), np.sin(phi), 0.0])
        tangent = np.array([-np.sin(phi), np.cos(phi), 0.0])
        R = np.column_stack(([0, 0, -1], tangent, radial))
        # Offset from gripperframe to centre of a 24 mm tile between asymmetric jaws.
        half_width = (
            self.scene.config["tile_size"][0] / 2 if half_width is None else half_width
        )
        offset = 0.020 - half_width
        pos = np.array(position, float) + offset * radial
        pos[2] = self.config["grasp_site_height"]
        return pos, R

    def plan_pick_place(self, tile: TileState, target):
        """Check pose reachability without changing live joints, controls or time."""
        _, R = self.grasp_pose(tile.position)
        axes = Rotation.from_quat(np.roll(tile.quaternion, -1)).as_matrix()
        dims = np.array(self.scene.config["tile_size"]) / 2
        half_width = float(np.sum(np.abs(axes.T @ R[:, 2]) * dims))
        pos, R = self.grasp_pose(tile.position, half_width)
        dest, Rdest = self.grasp_pose(target, half_width)
        height = self.config["pregrasp_height"]
        pre = pos.copy()
        pre[2] = height
        above = dest.copy()
        above[2] = height
        # Validate the complete set of waypoints before starting the grasp.
        seed = self.arm.get_joint_positions()
        for p, r in [(pre, R), (pos, R), (pre, R), (above, Rdest), (dest, Rdest)]:
            seed = self.arm.inverse(p, r, seed=seed)
        return pos, R, pre, dest, Rdest, above

    def can_pick_place(self, tile: TileState, target):
        try:
            self.plan_pick_place(tile, target)
        except ValueError:
            return False
        return True

    def pick_place(self, tile: TileState, target):
        pos, R, pre, dest, Rdest, above = self.plan_pick_place(tile, target)
        self.active_tile = tile.identity
        self.max_height = tile.position[2]
        self.bilateral_steps = 0
        self.forbidden_steps = self.limit_violations = 0
        self.arm.open_gripper()
        self.arm.move_to_pose(pre, R, 1.5)
        self.arm.move_to_pose(pos, R, 1.0)
        self.arm.close_gripper()
        self.arm.move_to_pose(pre, R, 1.0)
        lifted = self.scene.tile_pose(tile.identity)[2]
        grasp = lifted > 0.035 and self.bilateral_steps > 5
        if grasp:
            self.arm.move_to_pose(above, Rdest, 1.5)
            self.arm.move_to_pose(dest, Rdest, 1.0)
            self.arm.open_gripper()
            self.arm.move_to_pose(above, Rdest, 1.0)
        self.scene.step(0.7)
        final = self.scene.tile_pose(tile.identity)
        error = float(np.linalg.norm(final[:2] - np.asarray(target)[:2]))
        result = {
            "tile": tile.identity,
            "arm": self.side,
            "grasp_success": bool(grasp),
            "placement_success": bool(
                grasp
                and error < 0.015
                and abs(final[2] - self.scene.config["tile_size"][2] / 2) < 0.003
            ),
            "position_error_m": error,
            "lift_height_m": float(lifted),
            "maximum_height_m": float(self.max_height),
            "bilateral_contact_steps": self.bilateral_steps,
            "forbidden_collision_steps": self.forbidden_steps,
            "joint_limit_violation_steps": self.limit_violations,
            "final_pose": final.tolist(),
        }
        self.active_tile = None
        return result
