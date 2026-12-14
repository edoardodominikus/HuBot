"""Find a green top face near a click in a metric table plane. No motor I/O."""

import cv2
import numpy as np

from scripts.local_table import LocalCloud, estimate_table


def patch_at(survey, image, pixel, height):
    xy = survey.plane([pixel], height)[0, :2]
    coords = np.float32([[0, 0], [160, 0], [160, 160], [0, 160]])
    points = np.column_stack((xy + (80 - coords[:, ::-1]) / 2, np.full(4, height)))
    uv = survey.project(points).astype(np.float32)
    transform = cv2.getPerspectiveTransform(uv, coords)
    return cv2.warpPerspective(image, transform, (161, 161)), xy


def edges(gray, vertical):
    # Top faces can touch. Detect both green to background transitions and
    # thin dark grooves between two tiles with the same back color.
    axis = 1 if vertical else 0
    a, b = np.roll(gray, 3, axis), np.roll(gray, -3, axis)
    seam = np.minimum(a, b) - gray
    step = np.abs(a - b)
    strength = np.clip(np.maximum(seam / 10, step / 24), 0, 1)
    blurred = cv2.blur(strength, (1, 35) if vertical else (29, 1))
    precise = cv2.blur(
        np.minimum(np.abs(np.roll(gray, 1, axis) - np.roll(gray, -1, axis)) / 60, 1),
        (1, 35) if vertical else (29, 1),
    )
    return (
        0.3 * precise
        + 0.35 * blurred
        + 0.65 * cv2.dilate(blurred, np.ones((1, 5) if vertical else (5, 1), np.uint8))
    )


def fit_face(patch):
    # Rotate the metric patch so a 30 x 22 mm tile stands along its rows.
    # The click can be anywhere in the interior. Neighbors crossing the
    # search window compete on edge evidence, not on click distance.
    candidates = []
    for yaw in range(-90, 90, 3):
        transform = cv2.getRotationMatrix2D((80, 80), -yaw, 1)
        aligned = cv2.warpAffine(patch, transform, (161, 161))
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype("f")
        b, g, r = cv2.split(aligned.astype("f"))
        inside = cv2.blur((g - np.maximum(b, r) > 7).astype("f"), (37, 53))
        ex, ey = edges(gray, True), edges(gray, False)
        y, x = np.s_[48:113, 56:105]
        sides = np.stack([ex[y, 34:83], ex[y, 78:127], ey[18:83, x], ey[78:143, x]])
        weakest = sides.min(0)
        score = sides.mean(0) + 0.5 * weakest
        score[(weakest < 0.36) | (inside[y, x] < 0.94)] = -1
        for _ in range(2):
            _, value, _, (i, j) = cv2.minMaxLoc(score)
            if value < 0.85:
                break
            dx, dy = i - 24, j - 32
            offset = transform[:, :2].T @ np.array([dx, dy])
            candidates.append(
                (
                    value,
                    yaw,
                    -offset[::-1] / 2,
                    sides[:, j, i],
                    max(abs(dx) - 22, abs(dy) - 30),
                )
            )
            score[max(0, j - 8) : j + 9, max(0, i - 8) : i + 9] = -1
    if not candidates:
        raise ValueError(
            "No complete green face found. Choose the visible top of a stack."
        )
    candidates.sort(key=lambda c: -c[0])
    score, yaw, delta, strength, margin = candidates[0]
    if margin > -2:
        raise ValueError("Click is on a seam. Choose either side of it.")
    for value, angle, center, _, _ in candidates[1:]:
        if value < score - 0.055:
            break
        if (
            np.linalg.norm(center - delta) > 4
            or abs((angle - yaw + 90) % 180 - 90) > 12
        ):
            raise ValueError("Two possible tile faces. Choose further inside one tile.")
    return delta, yaw, (strength / 1.3).tolist()


def select_face(check, image, depth, uv, layer, rgb_ns, depth_ns):
    from scripts.pin_target import add_geometry, same_face

    original = check.inspect(depth, uv, layer, rgb_ns, depth_ns)
    selected = original

    def reject(reason):
        return dict(selected, clicked_pixel=list(uv), geometry_block=reason)

    def fit(pixel, z):
        patch, xy = patch_at(check.s, image, pixel, z)
        delta, yaw, strength = fit_face(patch)
        center = xy + delta
        point = check.s.project([[*center, z]])[0]
        return point, yaw, strength

    try:
        first, angle, _ = fit(uv, original["expected_mm"])
        pin = tuple(map(int, np.rint(first)))
        selected = check.inspect(depth, pin, layer, rgb_ns, depth_ns)
        try:
            table = estimate_table(check, image, depth, pin, original["expected_mm"])
        except ValueError as exc:
            selected = dict(selected, reason=str(exc), depth_status=str(exc))
            selected.pop("projected_surface_mm", None)
            return reject(str(exc))
        cloud = LocalCloud(check, table)
        measured = check.inspect(depth, pin, layer, rgb_ns, depth_ns, local=table)
        selected = measured
        if "projected_surface_mm" not in measured:
            return reject("Face center: " + measured["reason"])
        z = measured["height_mm"]
        second, yaw, strength = fit(pin, z)
        if (
            np.linalg.norm(first - second) > 4
            or abs((angle - yaw + 90) % 180 - 90) > 12
        ):
            return reject("Outline changed at measured depth. Check the visible face.")
        # Confirm the depth on two different interior regions. Do not use
        # boundary depth, which often belongs to the tile below.
        rows = []
        center = check.s.plane([second], z)[0, :2]
        axis = np.deg2rad(yaw)
        for dist in (0, 4, -4):
            pos = center + dist * np.array([np.cos(axis), np.sin(axis)])
            sample = check.s.project([[*pos, z]])[0]
            pixel = tuple(map(int, np.rint(sample)))
            row = check.inspect(depth, pixel, layer, rgb_ns, depth_ns, local=table)
            if not dist:
                selected = row
            if "projected_surface_mm" not in row:
                if not dist:
                    return reject("Face center: " + row["reason"])
                continue
            if abs(row["height_mm"] - z) > 3:
                return reject("Depth varies across this face")
            c = check.s.plane([second], row["height_mm"])[0, :2]
            add_geometry(cloud, depth, row, c, yaw, strength)
            rows.append(row)
        if same_face(rows, uv) is None:
            return reject(
                "Seam or uncertain depth. Click further inside one green face."
            )
        return dict(
            rows[0],
            clicked_pixel=list(uv),
            original_height_mm=original.get("height_mm"),
            face_samples=len(rows),
            face_center_uv=second.round(2).tolist(),
            reason="Green face fitted and center depth checked",
        )
    except ValueError as exc:
        return reject(str(exc))
