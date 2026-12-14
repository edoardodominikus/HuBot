"""Sample projected public tile surfaces with the simulated arms parked."""

import argparse
import json

import mujoco
import numpy as np

from scripts.audit_symmetric import PlayerCameras, opening
from scripts.commission_table import Survey
from scripts.connected_wall import configure, exposed, proposed_rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pose")
    parser.add_argument("--slide", action="store_true")
    args = parser.parse_args()
    s = Survey(args.pose)
    c = configure(PlayerCameras())
    try:
        opening(c)
        m, d = c.scene.model, c.scene.data
        results = {}
        for k, x, y, w, h in (proposed_rows if args.slide else exposed)():
            pts = np.array(
                [
                    [y - 275 + v, 275 - x + u, 14.2]
                    for u in np.linspace(-w / 2, w / 2, 9)
                    for v in np.linspace(-h / 2, h / 2, 9)
                ]
            )
            hits = []
            for pt, uv in zip(pts, s.project(pts)):
                if min(uv) < 0 or np.any(uv >= [1280, 720]):
                    hits.append("outside")
                    continue
                ray = (pt - s.eye) / 1000
                length = np.linalg.norm(ray)
                hit = np.zeros(1, np.int32)
                t = mujoco.mj_ray(
                    m,
                    d,
                    s.eye / 1000,
                    ray / length,
                    np.array([1, 1, 1, 0, 0, 0], np.uint8),
                    1,
                    -1,
                    hit,
                )
                if 0 <= t < length - 0.001:
                    hits.append(m.body(m.geom_bodyid[hit[0]]).name)
            results[k] = dict(clear=81 - len(hits), blockers=sorted(set(hits)))
        print(
            json.dumps(dict(simulation=True, pose=s.version, results=results), indent=2)
        )
    finally:
        c.scene.close()
