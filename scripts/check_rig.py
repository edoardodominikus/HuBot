"""Compare a physical pose with the unchanged multiplayer model on CPU."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from demos.lack_wall_turn import top_down
from demos.player_cameras import PLAYER_CAMERA, PlayerCameras
from scripts.audit_symmetric import (
    PlayerTable,
    calibration,
    dealer_draws,
    opening,
    report,
    start_hand,
)
from scripts.commission_table import Survey


def analyze(c, s, out):
    g = opening(c)
    cam = c.scene.model.camera(PLAYER_CAMERA)
    old = calibration(c)
    np.testing.assert_allclose(s.K, c.rgb_intrinsic)
    cam.pos[:] = s.eye / 1000
    cam.quat[:] = np.roll(
        (Rotation.from_matrix(s.R.T @ np.diag([1, -1, -1]))).as_quat(), 1
    )
    g = opening(c)
    now = calibration(c)
    np.testing.assert_allclose(now.world_from_camera[:3, :3], s.R.T, atol=1e-7)
    np.testing.assert_allclose(now.world_from_camera[:3, 3] * 1000, s.eye)
    points = [p[:3] - [0.007, 0, 0] for p in c.layout.racks[0]]
    diff = np.linalg.norm(
        now.world_to_pixel(points) - old.world_to_pixel(points), axis=1
    )
    np.testing.assert_allclose(now.world_to_pixel(points), s.rack(), atol=0.01)
    frame = c.scan_views(g)["hubot_pov"][0]
    raw = cv2.imread(str(s.path.with_name("rgb.png")))
    rows = []
    for img, title in [
        (raw, "Physical RGB   /   calibration frame"),
        (frame, "MuJoCo   /   same lens, parked arms, reference deal"),
    ]:
        img = img.copy()
        for u, v in np.rint(s.rack()).astype(int):
            cv2.circle(img, (u, v), 6, (0, 234, 255), 2)
        cv2.putText(
            img,
            title,
            (22, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        rows.append(img)
    cv2.imwrite(str(out / "comparison.jpg"), np.vstack(rows))
    visibility = c.sensor_views["rack_reader"]["visibility"]
    arm = c.arms["left"]
    base = c.scene.data.body("left_base").xpos[:2]
    grips = {}
    for i, pose in enumerate(c.layout.racks[0], 1):
        p = pose[:2]
        r = (p - base) / np.linalg.norm(p - base)
        grips[i] = []
        for sign in (1, -1):
            for tilt in [0, 10, 20, 30]:
                try:
                    q = arm.inverse(
                        np.r_[p + [sign * 0.006, 0], 0.019],
                        top_down(sign, r, tilt),
                        seed=c.parks["left"],
                        tolerance=0.005,
                    )
                    grips[i].append(dict(sign=sign, tilt=tilt, roll=q[-2]))
                except ValueError:
                    continue
    runs = {}
    for seed in range(100):
        game = start_hand(PlayerTable().match, seed)
        dealer_draws(game)
        audit = report(c, game)
        runs[seed] = dict(
            incomplete={k: v for k, v in audit["samples"].items() if v < 81},
            targets=len(audit["samples"]),
            blockers=audit["blockers"],
            blocked_work=audit["work_points_blocked"],
        )
    return dict(
        source="simulation",
        pose=s.version,
        side_rack_y_mm=[float(c.layout.racks[seat][0][1] * 1000) for seat in (1, 3)],
        max_rack_shift_px=float(max(diff)),
        depth_visible=visibility.count("surface visible"),
        clear=sum(not item["incomplete"] for item in runs.values()),
        runs=runs,
        grips=grips,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pose", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--side-inset-mm",
        type=int,
        choices=range(0, 9),
        default=0,
        help="Test both side racks closer to the table center in memory only.",
    )
    p.add_argument(
        "--connected-wall",
        action="store_true",
        help="Use connected wall and 30 mm side racks",
    )
    args = p.parse_args()
    if args.connected_wall and args.side_inset_mm:
        p.error("Connected wall fixes the side inset at 5 mm")
    args.out.mkdir(parents=True, exist_ok=False)
    c = PlayerCameras()
    try:
        if args.connected_wall:
            from scripts.connected_wall import configure

            configure(c)
        for seat in (1, 3):
            for slot in c.layout.racks[seat]:
                slot[1] += (2 - seat) * args.side_inset_mm / 1000
        result = analyze(c, Survey(args.pose), args.out)
        (args.out / "audit.json").write_text(json.dumps(result, indent=2))
        print(result["clear"], result["depth_visible"], result["max_rack_shift_px"])
    finally:
        c.scene.close()
