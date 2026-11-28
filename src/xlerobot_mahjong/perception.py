"""Calibrated RGB localization using colored tile faces, with no object-state input."""

from dataclasses import dataclass

import cv2
import numpy as np

from .manipulation import TileState


@dataclass
class CameraCalibration:
    intrinsic: np.ndarray
    world_from_camera: np.ndarray

    @classmethod
    def from_mujoco(cls, model, data, name="overhead", width=640, height=480):
        cam = model.camera(name).id
        f = height / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
        T = np.eye(4)
        # MuJoCo camera looks along -Z with +Y up. CV uses +Z forward and +Y down.
        T[:3, :3] = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = data.cam_xpos[cam]
        return cls(K, T)

    def pixel_to_plane(self, pixels, height=0.0):
        p = np.atleast_2d(pixels)
        rays = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(self.intrinsic).T
        rays = rays @ self.world_from_camera[:3, :3].T
        origin = self.world_from_camera[:3, 3]
        if np.any(np.abs(rays[:, 2]) < 1e-10):
            raise ValueError("Ray parallel to plane")
        t = (height - origin[2]) / rays[:, 2]
        if np.any(t <= 0):
            raise ValueError("Plane lies behind the camera")
        return origin + t[:, None] * rays

    def world_to_pixel(self, points):
        p = np.atleast_2d(points)
        cv = (p - self.world_from_camera[:3, 3]) @ self.world_from_camera[:3, :3]
        if np.any(cv[:, 2] <= 0):
            raise ValueError("Point behind camera")
        hom = cv @ self.intrinsic.T
        return hom[:, :2] / hom[:, 2, None]


class VisionPerception:
    def __init__(self, calibration, tile_height=0.014):
        self.calibration = calibration
        self.tile_height = tile_height

    def observe(self, rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        groups = [[(35, 90)], [(0, 12), (175, 179)], [(90, 130)], [(130, 174)]]
        found = []
        for identity, ranges in enumerate(groups):
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(
                    hsv,
                    np.array([low, 75, 150], np.uint8),
                    np.array([high, 255, 255], np.uint8),
                )
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            candidates = [
                c
                for c in contours
                if 60 < cv2.contourArea(c) < 350
                and min(cv2.minAreaRect(c)[1]) > 7
                and cv2.contourArea(c) / max(np.prod(cv2.minAreaRect(c)[1]), 1) > 0.8
            ]
            if not candidates:
                continue
            c = max(candidates, key=cv2.contourArea)
            M = cv2.moments(c)
            uv = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
            center = self.calibration.pixel_to_plane([uv], self.tile_height + 0.0002)[0]
            points = self.calibration.pixel_to_plane(
                c[:, 0, :], self.tile_height + 0.0002
            )[:, :2]
            area = cv2.moments(points.astype(np.float32))
            covariance = (
                np.array([[area["mu20"], area["mu11"]], [area["mu11"], area["mu02"]]])
                / area["m00"]
            )
            _, vec = np.linalg.eigh(covariance)
            long = vec[:, -1]
            yaw = np.arctan2(long[1], long[0]) - np.pi / 2
            center[2] = self.tile_height / 2
            found.append(
                TileState(
                    identity, center, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                )
            )
        return found
