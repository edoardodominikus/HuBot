"""Simulate placement from a face up tile staged at B. No motor interface."""

import json
from unittest.mock import patch

import numpy as np

from demos import player_contact as pc
from demos.player_cameras import PLAYER_BUFFER, PlayerCameras
from scripts.audit_symmetric import opening
from scripts.connected_wall import configure, exposed


def trial(c, side, slot, previous=None, screen=False):
    opening(c)
    targets = {
        k: c.layout.flat_pose(0, [(y - 275) / 1000, (275 - x) / 1000])
        for k, x, y, _, _ in exposed()
    }

    def top(w):
        ids = [
            i
            for i in range(len(c.addresses))
            if np.linalg.norm(c.scene.tile_pose(i)[:2] - c.stacks[w][:2]) < 0.001
        ]
        return max(ids, key=lambda i: c.scene.tile_pose(i)[2])

    tile = top(0)
    source = c.layout.flat_pose(0, PLAYER_BUFFER)
    c.scene.set_tile_pose(tile, source)
    if previous:
        c.scene.set_tile_pose(top(1), targets[previous])
    result = dict(
        simulation=True, seed=24, side=side, slot=slot, previous=previous, lifted=False
    )
    original = pc.place_held

    def monitor(scene, arm, tile, park, settings, tracker, **kwargs):
        result["lifted"] = True
        if screen:
            p, R = arm.get_end_effector_pose()
            pose = scene.tile_pose(tile)
            offset = R.T @ (pose[:3] - p)
            rot = pc.axes(pose).T @ R
            checks = result["ik_only"] = {}
            for name, target in targets.items():
                rotation = pc.axes(target) @ rot
                q = scene.data.ctrl[arm.aids].copy()
                try:
                    for z in (settings["above_m"], settings["center_m"][2]):
                        q = arm.inverse(
                            np.r_[target[:2], z] - rotation @ offset,
                            rotation,
                            seed=q,
                            tolerance=settings["tolerance_m"],
                        )
                    checks[name] = "reachable"
                except ValueError as e:
                    checks[name] = str(e)
        try:
            original(scene, arm, tile, park, settings, tracker, **kwargs)
        finally:
            result["metrics"] = tracker.metrics()
            result["end_error_mm"] = (
                1000 * (scene.tile_pose(tile)[:3] - targets[slot][:3])
            ).tolist()

    with patch.object(pc, "place_held", monitor):
        try:
            pc.transfer(c, side, tile, source, targets[slot])
            result["status"] = "accepted"
        except ValueError as e:
            result["status"] = str(e)
    return result


if __name__ == "__main__":
    c = configure(PlayerCameras())
    try:
        for args in [
            ("left", "FL1", None, True),
            ("right", "FL8"),
            ("left", "FL2", "FL1"),
            ("left", "M11"),
            ("left", "M12", "M11"),
        ]:
            print(json.dumps(trial(c, *args)), flush=True)
    finally:
        c.scene.close()
