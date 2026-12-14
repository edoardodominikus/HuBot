"""CPU MuJoCo opening visibility at the saved D435i pose."""

import json
from collections import Counter

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.search_player_park import (
    ROOT,
    PlayerCameras,
    PlayerTable,
    blocked_targets,
    calibration,
    dealer_draws,
    geometry,
    opening,
    start_hand,
)

OUT = ROOT / "outputs/symmetric"


def report(c, g):
    ids = c.arrange(g)
    cal = calibration(c)
    origin = cal.world_from_camera[:3, 3]
    m, d = c.scene.model, c.scene.data
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    targets = {
        f"{kind}_{seat}_{index + 1}": c.scene.tile_pose(i).copy()
        for (kind, seat, index), i in ids.items()
        if kind != "hand" or seat != 0
    }
    # Pick the actual highest layer of each occupied stack.
    for i in range(len(ids), len(c.addresses)):
        pose = c.scene.tile_pose(i).copy()
        if pose[2] < 0:
            continue
        j = next(
            j
            for j, p in enumerate(c.stacks, 1)
            if np.linalg.norm(pose[:2] - p[:2]) < 0.001
        )
        name = f"wall_{j}"
        if name not in targets or pose[2] > targets[name][2]:
            targets[name] = pose
    counts, blockers = geometry(c)
    result = {f"rack_{i}": n for i, n in enumerate(counts, 1)}
    blocks = Counter(blockers)
    for name, pose in targets.items():
        x, y, z = (
            abs(Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix())
            @ c.layout.half_size
        )
        pts = pose[:3] + np.array(
            [
                [u, v, z]
                for u in np.linspace(0.002 - x, x - 0.002, 9)
                for v in np.linspace(0.002 - y, y - 0.002, 9)
            ]
        )
        result[name] = 0
        for p, pixel in zip(pts, cal.world_to_pixel(pts)):
            if min(pixel) < 0 or np.any(pixel >= c.rgb_size):
                blocks["outside"] += 1
                continue
            ray = p - origin
            length = np.linalg.norm(ray)
            t = mujoco.mj_ray(m, d, origin, ray / length, groups, 1, -1, hit)
            if 0 <= t < length - 0.001:
                blocks[m.body(m.geom_bodyid[hit[0]]).name] += 1
            else:
                result[name] += 1
    return dict(
        samples=result,
        blockers=dict(blocks),
        work_points_blocked=list(blocked_targets(c)),
        world_from_camera=cal.world_from_camera.tolist(),
        mounts=c.scene.config["robot"]["mounts"],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for profile in ("symmetric105", "symmetric"):
        c = PlayerCameras(profile=profile)
        try:
            g = opening(c)
            r = report(c, g)
            views = c.scan_views(g)
            r["depth"] = c.sensor_views["rack_reader"]["visibility"]
            for k, (im, _) in views.items():
                cv2.imwrite(str(OUT / f"{profile}_{k}.png"), im)
            (OUT / f"{profile}.json").write_text(json.dumps(r, indent=2))
            print(
                profile,
                len(r["samples"]),
                {k: v for k, v in r["samples"].items() if v < 81},
                r["blockers"],
            )
        finally:
            c.scene.close()

    c = PlayerCameras(profile="symmetric")
    try:
        stats = {}
        for seed in range(100):
            g = start_hand(PlayerTable().match, seed)
            dealer_draws(g)
            r = report(c, g)
            stats[seed] = dict(
                targets=len(r["samples"]),
                incomplete={k: v for k, v in r["samples"].items() if v < 81},
                blockers=r["blockers"],
            )
        (OUT / "openings.json").write_text(json.dumps(stats, indent=2))
        print(
            "Clear openings",
            sum(not s["incomplete"] for s in stats.values()),
            "of",
            len(stats),
        )
    finally:
        c.scene.close()
