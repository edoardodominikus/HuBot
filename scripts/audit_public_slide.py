"""CPU contact audit. Load adjacent rows for clearance, not a legal Mahjong deal."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from demos import player_contact
from demos.player_cameras import PLAYER_BUFFER, PlayerCameras
from demos.public_slide import slide
from scripts.audit_symmetric import opening
from scripts.connected_wall import configure, proposed_rows


def trial(c, k, replay=None, offset=0):
    opening(c)
    targets = {
        name: c.layout.flat_pose(0, [(y - 275) / 1000, (275 - x) / 1000])
        for name, x, y, _, _ in proposed_rows()
    }
    goal = targets[k]
    wall = []
    for stack in c.stacks:
        ids = [
            i
            for i in range(len(c.addresses))
            if np.linalg.norm(c.scene.tile_pose(i)[:2] - stack[:2]) < 0.001
        ]
        wall.extend(sorted(ids, key=lambda i: -c.scene.tile_pose(i)[2]))
    tile = wall.pop(0)
    src = c.layout.flat_pose(0, PLAYER_BUFFER)
    staged = src.copy()
    staged[1] += offset * 0.001
    c.scene.set_tile_pose(tile, staged)
    occupied = {}
    for key, p in targets.items():
        if p[0] == goal[0] and p[1] <= goal[1]:
            continue
        i = wall.pop(0)
        c.scene.set_tile_pose(i, p)
        occupied[key] = i
    res = dict(slot=k, simulation=True, seed=24, occupied=occupied)

    def monitor(scene, arm, tile, park, settings, tracker, **kw):
        try:
            slide(scene, arm, tile, park, settings, tracker, **kw)
        finally:
            res["metrics"] = tracker.metrics()
            res["error_mm"] = float(
                1000 * np.linalg.norm(scene.tile_pose(tile)[:3] - goal[:3])
            )
            res["delta_mm"] = (1000 * (scene.tile_pose(tile)[:3] - goal[:3])).tolist()

    try:
        frames, _ = player_contact.transfer(
            c, "left", tile, src, goal, placement=monitor
        )
        if replay is not None:
            replay(frames, tile, occupied)
        res["status"] = "accepted"
    except ValueError as e:
        res["status"] = str(e)
    return res


def batch(job):
    keys, scale, offset = job
    c = configure(PlayerCameras())
    for p in c.stacks:
        p[:2] *= scale
    try:
        for k in keys:
            print(
                json.dumps(
                    dict(trial(c, k, offset=offset), wall_scale=scale, offset_mm=offset)
                ),
                flush=True,
            )
    finally:
        c.scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset-mm", type=int, choices=(-1, 0, 1), default=0)
    parser.add_argument("--seam", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("slots", nargs="*")
    args = parser.parse_args()
    keys = args.slots or [k for k, *_ in proposed_rows()]
    with ProcessPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                batch,
                [
                    (
                        keys[i :: args.workers],
                        1.0005 if args.seam else 1.0,
                        args.offset_mm,
                    )
                    for i in range(min(len(keys), args.workers))
                ],
            )
        )
