"""Read only surface check. No motor imports or active calibration changes."""

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.commission_table import Survey, digest
from scripts.pin_target import pickup_candidate
from scripts.tile_face import select_face


class PickupCheck:
    def __init__(self, pose, registration):
        self.s = Survey(pose)
        self.registration = digest(registration)
        data = json.loads(Path(registration).read_text())
        self.serial = data["serial"]
        if not np.allclose(data["rgb_K"], self.s.K) or np.any(self.s.D):
            raise ValueError("RGB lens mismatch or unsupported distortion")
        self.K = np.array(data["depth_K"])
        self.R = np.array(data["rotation_column_major"]).reshape(3, 3, order="F")
        self.t = np.array(data["translation_m"]) * 1000
        self.scale = float(data["mm_per_unit"])
        if not (
            np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(self.R), 1)
            and np.linalg.norm(self.t) < 100
            and 0 < self.scale < 10
            and self.K.shape == (3, 3)
            and np.isfinite(self.K).all()
            and min(self.K[0, 0], self.K[1, 1]) > 0
        ):
            raise ValueError("Invalid depth registration")

    def points(self, depth, uv, radius=8):
        # Bound the native search by projecting the pin ray at workspace heights.
        ray = self.s.plane([uv, uv], np.array([[-25], [80]]))
        native = ((ray @ self.s.R.T + self.s.t - self.t) @ self.R) @ self.K.T
        xy = native[:, :2] / native[:, 2:]
        x, y = np.maximum(0, np.floor(xy.min(0)).astype(int) - 14 - radius)
        u, v = np.minimum([848, 480], np.ceil(xy.max(0)).astype(int) + 15 + radius)
        if x >= u or y >= v:
            raise ValueError("Outside depth view")
        crop = depth[y:v, x:u]
        j, i = np.nonzero(crop)
        z = crop[j, i] * self.scale
        rays = (
            np.column_stack((i + x, j + y, np.ones(len(i)))) @ np.linalg.inv(self.K).T
        )
        rgb = (rays * z[:, None]) @ self.R.T + self.t
        rgb = rgb[rgb[:, 2] > 0]
        pixels = rgb @ self.s.K.T
        delta = pixels[:, :2] / pixels[:, 2:] - uv
        return (rgb[np.linalg.norm(delta, axis=1) <= radius] - self.s.t) @ self.s.R

    def inspect(self, depth, uv, layer, rgb_ns, depth_ns, *, local=None):
        if depth.shape != (480, 848) or depth.dtype != np.uint16:
            raise ValueError("Expected native 848 by 480 Z16 depth")
        if layer not in ("upper", "lower") or not (
            0 <= uv[0] < 1280 and 0 <= uv[1] < 720
        ):
            raise ValueError("Invalid pin or layer")
        skew = abs(rgb_ns - depth_ns) / 1e6
        if skew > 80:
            raise ValueError("RGB and depth arrivals differ by more than 80 ms")
        expected = 28 if layer == "upper" else 14
        point = self.s.plane([uv], expected)[0]
        if max(abs(point[:2])) > 275:
            raise ValueError("Pin outside table")
        # A fitted top face is foreshortened. Keep the three interior probes
        # away from its boundary and still require 15 native points per probe.
        radius = 5 if local is not None else 8
        samples = self.points(depth, uv, radius)
        result = dict(
            motion_allowed=False,
            calibration_verified=False,
            pose=self.s.version,
            registration=self.registration,
            pin=list(uv),
            rgb_ns=rgb_ns,
            depth_ns=depth_ns,
            skew_ms=round(skew, 2),
            expected_mm=expected,
            samples=len(samples),
            sample_radius_px=radius,
            depth_status="Raw measurement only",
            reference_count=0,
            layer_consistent=False,
        )
        if local is not None:
            result.update(local.describe(), depth_status="Insufficient target depth")
        if len(samples) < 15:
            return dict(result, reason="Insufficient depth near pin")
        z = samples[:, 2]
        low, h, high = np.percentile(z, [10, 50, 90])
        result.update(
            raw_height_mm=round(float(h), 2),
            raw_surface_mm=self.s.plane([uv], h)[0].round(2).tolist(),
            spread_mm=round(float(high - low), 2),
        )
        if local is not None:
            # The reference is local to this frame and is evaluated at each
            # probe's native registered location. Never persist a global offset.
            reference = float(local.level(np.median(samples, axis=0)))
            h -= reference
            # Descriptive spread, not a confidence interval or positioning error.
            uncertainty = float(np.hypot(local.scatter, (high - low) / 2))
            result.update(
                tabletop_mm=round(reference, 2),
                corrected_height_mm=round(float(h), 2),
                uncertainty_mm=round(uncertainty, 2),
                projection_model="Local depth bias, unverified",
            )
        result["height_mm"] = round(float(h), 2)
        if high - low > 6:
            reason = "Mixed heights or noisy depth"
            return dict(result, reason=reason, depth_status=reason)
        if local is not None and local.margin < 5:
            reason = "One sided tabletop estimate only. Expose paper around this tile"
            return dict(result, reason=reason, depth_status=reason)
        if abs(h - expected) > 4:
            reason = "Height disagrees with selected layer"
            return dict(result, reason=reason, depth_status=reason)
        if local is not None:
            result.update(
                layer_consistent=True,
                depth_status="Local height matches layer. Calibration unverified",
            )
        return dict(
            result,
            reason="Height consistent only. Verify tile center and clearance",
            projected_surface_mm=self.s.plane([uv], h)[0].round(2).tolist(),
        )

    def live(self, feeds, uv, layer):
        rgb, depth = feeds["rgb"], feeds["depth"]
        if rgb.device.get("usb_port") != depth.device.get(
            "usb_port"
        ) or not rgb.device.get("usb_port"):
            raise ValueError("RGB and depth must share a USB device")
        from scripts.physical_session import synchronized

        pair = synchronized(feeds, ("rgb", "depth"), {})
        image, r = pair.get("rgb", (None, 0))
        frame, d = pair.get("depth", (None, 0))
        now = time.monotonic()
        if (
            rgb.error
            or depth.error
            or image is None
            or frame is None
            or image.shape != (720, 1280, 3)
            or not all(0 <= now - t < 0.5 for t in (r, d))
        ):
            raise ValueError("Missing or stale RGBD pair")
        row = select_face(self, image, frame, uv, layer, round(r * 1e9), round(d * 1e9))
        still = image.copy()
        cv2.drawMarker(still, uv, (255, 255, 255), cv2.MARKER_CROSS, 11, 1)
        if "geometry" in row:
            geo = row["geometry"]
            cv2.polylines(
                still, [np.array(geo["face_uv"], np.int32)], True, (255, 225, 75), 2
            )
            for p in geo["neighbor_probes"]:
                cv2.circle(
                    still,
                    tuple(p["pixel"]),
                    7,
                    (40, 60, 255) if p["obstruction"] else (0, 190, 255),
                    2,
                )
        if hasattr(self, "survey"):
            row["candidates"] = [
                pickup_candidate(row, self.survey, side) for side in ("right", "left")
            ]
        if "geometry" in row:
            center = tuple(row["pin"])
            cv2.circle(still, center, 8, (255, 195, 65), 2)
            cv2.circle(still, center, 2, (255, 195, 65), -1)
        ok, buf = cv2.imencode(".jpg", still)
        if not ok:
            raise ValueError("Could not encode evidence")
        return dict(row, jpeg=base64.b64encode(buf).decode("ascii"))


def replay(folder, registration, uv, layer):
    check = PickupCheck(folder.parent.parent / "pose.json", registration)
    meta = json.loads((folder / "bundle.json").read_text())
    path = folder / "depth.png"
    if (
        meta["calibration"] != check.s.version
        or digest(path) != meta["image_sha256"]["depth"]
        or digest(folder / "rgb.png") != meta["image_sha256"]["rgb"]
    ):
        raise ValueError("Bundle evidence mismatch")
    stamps = meta["arrival_monotonic_ns"]
    frame = cv2.imread(str(path), -1)
    return select_face(
        check,
        cv2.imread(str(folder / "rgb.png")),
        frame,
        uv,
        layer,
        stamps["rgb"],
        stamps["depth"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("registration", type=Path)
    p.add_argument("pixel", type=int, nargs=2)
    p.add_argument("layer", choices=["upper", "lower"])
    a = p.parse_args()
    print(json.dumps(replay(a.bundle, a.registration, a.pixel, a.layer), indent=2))
