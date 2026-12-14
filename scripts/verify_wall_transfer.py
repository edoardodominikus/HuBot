"""Camera postconditions for an upper connected tile moved face down to a buffer.

This checks visible changes only. Parking, human exclusion, the wrist witness
and gripper contents must be independently observed by the safety provider.
Never use depth at the destination as collision clearance for the path.
"""

import time

import numpy as np

from scripts.execution_supervisor import digest, require
from scripts.local_table import estimate_table
from scripts.tile_face import select_face


def inspect_spot(check, rgb, depth, r, d, xy, expected):
    pixel = tuple(int(v) for v in np.rint(check.s.project([[*xy, expected]])[0]))
    u, v = pixel
    require(9 <= u < 1271 and 9 <= v < 711, "Spot outside camera")
    if expected:
        row = select_face(
            check, rgb, depth, pixel, "upper" if expected == 28 else "lower", r, d
        )
        require(
            row.get("layer_consistent") is True and "geometry" in row,
            row.get("geometry_block", "Missing green face"),
        )
        center = row["geometry"]["center_mm"]
        require(
            np.linalg.norm(np.subtract(center[:2], xy)) <= 4,
            "Face moved away from expected location",
        )
        require(
            abs(row["corrected_height_mm"] - expected) + row["uncertainty_mm"] <= 4,
            "Height or uncertainty exceeds layer tolerance",
        )
        return dict(
            id=row["target_id"], center_mm=center, height_mm=row["corrected_height_mm"]
        )
    table = estimate_table(check, rgb, depth, pixel, 0)
    require(table.margin >= 5, "Buffer reference does not surround center")
    points = check.points(depth, pixel)
    require(len(points) >= 15, "Insufficient buffer depth")
    z = points[:, 2] - table.level(points)
    require(
        np.percentile(abs(z), 90) + table.scatter <= 4,
        "Buffer center is occupied or uncertain",
    )
    patch = rgb[v - 6 : v + 7, u - 6 : u + 7].astype(float)
    green = patch[:, :, 1] - np.maximum(patch[:, :, 0], patch[:, :, 2])
    require(np.mean(green > 7) < 0.2, "Unexpected green face in buffer")
    return dict(center_mm=list(xy), height_mm=float(np.median(z)))


class WallVerifier:
    """Inject as SO101Adapter.verify only with a trusted independent guard.

    The local plan includes source_xy_mm, buffer_xy_mm, registration and
    calibration hashes. The guard returns current safety evidence, including
    measured gripper and wrist state, for this plan digest.
    """

    def __init__(self, check, feeds, plan, guard):
        self.key = digest(plan)
        self.source = tuple(plan["source_xy_mm"])
        self.buffer = tuple(plan["buffer_xy_mm"])
        self.calibration = plan["calibration"]
        self.registration = plan["registration"]
        for xy in (self.source, self.buffer):
            require(
                len(xy) == 2 and np.isfinite(xy).all() and max(map(abs, xy)) <= 250,
                "Invalid transfer coordinates",
            )
        require(
            np.linalg.norm(np.subtract(self.source, self.buffer)) >= 40,
            "Transfer points overlap",
        )
        self.check, self.feeds, self.guard = check, feeds, guard

    def __call__(self, key, stage, end):
        require(
            key == self.key
            and self.check.s.version == self.calibration
            and self.check.registration == self.registration,
            "Plan or camera changed",
        )
        require(stage in ("approach", "grab", "place"), "Invalid stage")
        rgb, depth = self.feeds["rgb"], self.feeds["depth"]
        port = rgb.device.get("usb_port")
        require(
            port and port == depth.device.get("usb_port"),
            "Different RGB and depth devices",
        )
        latest_r = latest_d = end
        views = []
        while len(views) < 3:
            require(time.monotonic_ns() - end < 1_900_000_000, "Postcondition timeout")
            image, r = rgb.get()
            frame, d = depth.get()
            require(
                not rgb.error
                and not depth.error
                and image is not None
                and frame is not None,
                "Camera unavailable during verification",
            )
            r, d = round(r * 1e9), round(d * 1e9)
            if r <= latest_r or d <= latest_d:
                time.sleep(0.005)
                continue
            now = time.monotonic_ns()
            require(
                all(0 <= now - t < 500_000_000 for t in (r, d))
                and abs(r - d) <= 80_000_000,
                "Stale or unsynchronized verification",
            )
            source = inspect_spot(
                self.check,
                image,
                frame,
                r,
                d,
                self.source,
                28 if stage == "approach" else 14,
            )
            buffer = inspect_spot(
                self.check,
                image,
                frame,
                r,
                d,
                self.buffer,
                14 if stage == "place" else 0,
            )
            views.append(dict(rgb_ns=r, depth_ns=d, source=source, buffer=buffer))
            latest_r, latest_d = r, d
        for spot in ("source", "buffer"):
            heights = [v[spot]["height_mm"] for v in views]
            require(
                max(heights) - min(heights) <= 3, "Inconsistent postcondition heights"
            )
        evidence = self.guard()
        require(
            evidence["wrist_ns"] > end
            and 0 <= time.monotonic_ns() - evidence["wrist_ns"] < 500_000_000,
            "Stale wrist confirmation",
        )
        held = stage == "grab"
        require(
            evidence["wrist_tile_held"] is held and evidence["gripper_loaded"] is held,
            "Wrist and gripper evidence do not confirm expected load",
        )
        return dict(
            evidence,
            stage=stage,
            camera_ns=min(latest_r, latest_d),
            observation=digest(views),
            views=views,
            success=True,
        )
