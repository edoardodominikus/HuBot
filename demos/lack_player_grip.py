"""Visible, constraint-based grip for scripted human tile handling in MuJoCo."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BODY = "opponent_player_grip"
OFF_TABLE = np.array([0.36, 0, 0.42])
PALM_OFFSET = np.array([0.0, 0.0, 0.031])


def add_player_grip(root, tile_count):
    body = ET.SubElement(
        root.find("worldbody"), "body", name=BODY, mocap="true", pos="0.36 0 0.42"
    )
    ET.SubElement(
        body,
        "geom",
        type="ellipsoid",
        size=".025 .018 .011",
        rgba=".69 .43 .32 1",
        contype="0",
        conaffinity="0",
    )
    for sign in (-1, 1):
        ET.SubElement(
            body,
            "geom",
            type="capsule",
            fromto=f"{sign * 0.016} 0 -.004 {sign * 0.014} 0 -.032",
            size=".004",
            rgba=".76 .51 .39 1",
            contype="0",
            conaffinity="0",
        )
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for tile in range(tile_count):
        ET.SubElement(
            equality,
            "weld",
            name=f"player_grip_tile_{tile}",
            body1=BODY,
            body2=f"tile_{tile}",
            active="false",
            relpose="0 0 -.031 1 0 0 0",
            solref=".004 1",
        )


class PlayerGrip:
    """Move the scripted player's hand continuously; let the weld carry the tile."""

    def __init__(self, scene, capture):
        self.scene = scene
        self.capture = capture
        self.mocap = scene.model.body(BODY).mocapid.item()

    def _move(self, point, rotation, seconds, stage):
        scene = self.scene
        d = scene.data
        start = d.mocap_pos[self.mocap].copy()
        old_rotation = Rotation.from_quat(np.roll(d.mocap_quat[self.mocap], -1))
        rotate = Slerp([0, 1], Rotation.concatenate([old_rotation, rotation]))
        steps = max(1, round(seconds / scene.model.opt.timestep))
        for k in range(1, steps + 1):
            fraction = k / steps
            blend = fraction**2 * (3 - 2 * fraction)
            d.mocap_pos[self.mocap] = start + blend * (point - start)
            d.mocap_quat[self.mocap] = np.roll(rotate(blend).as_quat(), 1)
            mujoco.mj_step(scene.model, d)
            self.capture(stage)

    def transfer(self, tile, destination, stage, seconds=0.8):
        scene = self.scene
        model = scene.model
        source = scene.tile_pose(tile)
        src_tile = Rotation.from_quat(np.roll(source[3:], -1))
        dst_tile = Rotation.from_quat(np.roll(destination[3:], -1))
        up = np.array([0.0, 0.0, 1.0])
        facing = src_tile.inv().apply(up) + dst_tile.inv().apply(up)
        if np.linalg.norm(facing) < 1e-6:
            facing = src_tile.inv().apply(up)
        grip_rotation, _ = Rotation.align_vectors(
            [facing / np.linalg.norm(facing)], [up]
        )
        src_rotation = src_tile * grip_rotation
        dst_rotation = dst_tile * grip_rotation
        src = source[:3] + src_rotation.apply(PALM_OFFSET)
        dst = np.asarray(destination[:3]) + dst_rotation.apply(PALM_OFFSET)
        high = np.array([0, 0, 0.065])
        self._move(src + high, src_rotation, 0.30, "Player reaches toward the tile")
        self._move(src, src_rotation, 0.33, "Player grips the tile")
        equality = model.equality(f"player_grip_tile_{tile}").id
        model.eq_data[equality, 6:10] = np.roll(grip_rotation.inv().as_quat(), 1)
        scene.data.eq_active[equality] = 1
        try:
            self._move(src + high, src_rotation, 0.33, "Player lifts the tile")
            self._move(dst + high, dst_rotation, seconds, stage)
            self._move(dst, dst_rotation, 0.42, "Player sets the tile down")
            self._move(dst, dst_rotation, 0.18, "Tile settles")
        finally:
            scene.data.eq_active[equality] = 0
        self._move(dst + high, dst_rotation, 0.32, "Player releases")
        self._move(OFF_TABLE, Rotation.identity(), 0.35, "Player moves their hand away")
        final = scene.tile_pose(tile)
        error = float(np.linalg.norm(final[:3] - destination[:3]))
        if error > 0.008:
            raise RuntimeError(f"Player grip placement missed by {error * 1000:.1f} mm")
        return error
