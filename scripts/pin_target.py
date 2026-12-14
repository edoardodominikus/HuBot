"""Metric face and neighboring surface estimates for one RGBD pin. No motor I/O."""

import cv2
import numpy as np


def match_target(tiles, xy, yaw=None):
    """Never switch to the best scoring detection or a neighbor during refinement."""
    matches = []
    for t in tiles:
        if np.linalg.norm(np.array([t["x_mm"], t["y_mm"]]) - xy) > 6:
            continue
        if np.any(np.abs(np.sort(t["size_mm"]) - [22, 30]) > 4):
            continue
        if yaw is not None and abs((t["yaw_deg"] - yaw + 90) % 180 - 90) > 12:
            continue
        matches.append(t)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one tile at selected position, found {len(matches)}"
        )
    return matches[0]


def back_edges(patch):
    # 2 pixels/mm. Search a rigid 22 x 30 mm face near the pin.
    # Require evidence on every edge, including seams between green backs.
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, g, r = cv2.split(patch.astype(np.float32))
    green = g - np.maximum(r, b) > 7
    if green[74:87, 74:87].mean() < 0.75:
        raise ValueError("Pin is not on a clear green back")
    v, u = np.mgrid[-12:13:2, -12:13:2]
    c = np.stack([u.ravel(), v.ravel()], axis=1) + 80
    fits = []
    for yaw in range(-90, 90, 3):
        a = np.deg2rad(yaw)
        along = np.array([-np.sin(a), -np.cos(a)])
        cross = np.array([-np.cos(a), np.sin(a)])
        sides = []
        for normal, tangent, d, length in [
            (along, cross, 30, 16),
            (cross, along, 22, 23),
        ]:
            for sign in (1, -1):
                line = (
                    sign * d * normal
                    + np.linspace(-length, length, 17)[:, None] * tangent
                )
                # Sample across a narrow strip. A dark seam can have bright green on both sides.
                points = (
                    c[:, None, None, :]
                    + line[:, None, :]
                    + np.arange(-4, 5)[None, :, None] * normal
                )
                i, j = np.rint(points).astype(int).transpose(3, 0, 1, 2)
                section = gray[j, i]
                contrast = np.ptp(section, axis=2)
                sides.append(np.minimum(contrast / 18, 1).mean(axis=1))
        strengths = np.stack(sides)
        score = strengths.mean(axis=0) + 0.5 * strengths.min(axis=0)
        for idx in np.flatnonzero(strengths.min(axis=0) > 0.32):
            fits.append((score[idx], yaw, idx, strengths[:, idx]))
    if not fits:
        raise ValueError("Four tile edges not resolved")
    # Oblique side walls can score as a rectangle when one short edge
    # has little support. Require all four edges before ranking by contrast.
    fits.sort(key=lambda t: -t[0])
    best, yaw, idx, strength = fits[0]
    if np.min(strength) < 0.50:
        raise ValueError("Ambiguous tile orientation or center")
    for score, other, k, _ in fits[1:]:
        if score < best - 0.035:
            break
        if abs((other - yaw + 90) % 180 - 90) > 12 or np.linalg.norm(c[k] - c[idx]) > 8:
            raise ValueError("Ambiguous tile orientation or center")
    return (80 - c[idx, ::-1]) / 2, yaw, strength.round(3).tolist()


def describe(check, image, depth, row):
    if "projected_surface_mm" not in row:
        return
    s = check.s
    x, y, z = row["projected_surface_mm"]
    row["target_id"] = (
        f"{row['pose'][:12]}/{row['rgb_ns']}/{row['pin'][0]}/{row['pin'][1]}/{row['expected_mm']}"
    )
    v, u = np.mgrid[-80:81, -80:81]
    coords = np.stack([x - v / 2, y - u / 2, np.full_like(v, z, dtype=float)], axis=-1)
    uv = s.project(coords.reshape(-1, 3)).reshape(*u.shape, 2)
    patch = cv2.remap(image, uv.astype("f"), None, cv2.INTER_LINEAR)
    try:
        delta, yaw, strength = back_edges(patch)
    except ValueError as exc:
        row["geometry_block"] = str(exc)
        return
    add_geometry(check, depth, row, np.array([x, y]) + delta, yaw, strength)


def add_geometry(check, depth, row, center, yaw, strength):
    s = check.s
    z = row["height_mm"]
    row["target_id"] = (
        f"{row['pose'][:12]}/{row['rgb_ns']}/{row['pin'][0]}/{row['pin'][1]}/{row['expected_mm']}"
    )
    a = np.deg2rad(yaw)
    along = np.array([np.cos(a), np.sin(a)])
    cross = np.array([-np.sin(a), np.cos(a)])
    corners = [
        [*center_plus, z]
        for center_plus in (
            center + i * 15 * along + j * 11 * cross
            for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        )
    ]
    adjacent = []
    for sign in (-1, 1):
        p = s.project([[*(center + sign * 22 * cross), z]])[0]
        cloud = check.points(depth, p)
        h = float(np.median(cloud[:, 2])) if len(cloud) >= 15 else None
        adjacent.append(
            dict(
                pixel=p.round().astype(int).tolist(),
                height_mm=None if h is None else round(h, 2),
                obstruction=h is not None and h >= z - 7,
            )
        )
    row["geometry"] = dict(
        center_mm=[*center.round(2), z],
        yaw_deg=yaw,
        edge_support=strength,
        face_uv=s.project(corners).round().astype(int).tolist(),
        jaw_axis_deg=(yaw + 180) % 180 - 90,
        neighbor_probes=adjacent,
        finger_sweeps=finger_sweeps(check, depth, center, z, along, cross),
    )
    row["geometry_block"] = (
        "Adjacent surface at jaw height"
        if any(p["obstruction"] for p in adjacent)
        else "Finger clearance not verified"
    )


def pickup_candidate(row, survey, arm):
    """Propose a center and jaw axis for review. Never returns an executable pose."""
    blocks = ["Parking, swept path and wrist alignment unverified"]
    if arm not in ("left", "right") or row["pose"] != survey["calibration"]:
        raise ValueError("Arm or camera survey mismatch")
    if not survey["verified"] or not row["calibration_verified"]:
        blocks.append("Camera and arm transformations unverified")
    result = dict(
        arm=arm, motion_allowed=False, blocks=blocks, target_id=row.get("target_id")
    )
    if "geometry_block" in row:
        blocks.append(row["geometry_block"])
    if "geometry" not in row:
        blocks.append(row["reason"])
        return result
    geo = row["geometry"]
    x, y, z = geo["center_mm"]
    # 7 mm below the measured face, half the physical tile thickness.
    result.update(
        table_center_mm=[x, y, round(z - 7, 2)], jaw_axis_deg=geo["jaw_axis_deg"]
    )
    nominal = np.asarray(survey["arms"][arm]["nominal_base_from_table"])
    result["nominal_base_center_mm"] = (
        (nominal @ [x, y, z - 7, 1])[:3].round(2).tolist()
    )
    return result


def finger_sweeps(check, depth, center, z, along, cross):
    """Compare native depth with the 8 mm wide tip sweep at half tile depth.
    Only direct observations count. Never infer space behind an occluding edge.
    """
    result = []
    for width, axis, tangent in ((22, cross, along), (30, along, cross)):
        tips = []
        for sign in (-1, 1):
            outward = sign * axis
            middle = center + (width / 2 + 4) * outward
            pixel = check.s.project([[*middle, z]])[0]
            # Gather a wider patch than the tip to cover the 7 mm vertical approach.
            cloud = check.points(depth, pixel, radius=26)
            diff = cloud[:, :2] - middle
            u, v = diff @ outward, diff @ tangent
            inside = (np.abs(u) <= 4) & (np.abs(v) <= 4)
            h = cloud[inside, 2]
            quadrants = set(zip(u[inside] > 0, v[inside] > 0))
            high = int(np.count_nonzero(h >= z - 7))
            status = "obstruction" if high >= 3 else "unknown"
            if len(h) >= 12 and len(quadrants) == 4 and np.max(h) < z - 11:
                status = "lower surface observed"
            tips.append(
                dict(
                    pixel=pixel.round().astype(int).tolist(),
                    samples=len(h),
                    occupied=high,
                    quadrants=len(quadrants),
                    status=status,
                )
            )
        result.append(dict(width_mm=width, tips=tips, clearance_verified=False))
    return result


def same_face(candidates, pin):
    """Require a consistent rectangle around the original click, away from seams."""
    valid = []
    for row in candidates:
        if not row.get("geometry"):
            continue
        geo = row["geometry"]
        corners = np.asarray(geo["face_uv"], np.float32)
        if cv2.pointPolygonTest(corners, tuple(map(float, pin)), True) < 2:
            continue
        if cv2.pointPolygonTest(corners, tuple(map(float, row["pin"])), True) < 2:
            continue
        valid.append(row)
    if len(set(tuple(r["pin"]) for r in valid)) < 2:
        return None
    centers = np.asarray([r["geometry"]["center_mm"] for r in valid])
    yaw = np.asarray([r["geometry"]["yaw_deg"] for r in valid])
    if (
        np.max(np.linalg.norm(centers[:, None] - centers, axis=2)) > 5
        or np.max(np.abs((yaw[:, None] - yaw + 90) % 180 - 90)) > 12
    ):
        return None

    def central(r):
        face = np.mean(r["geometry"]["face_uv"], axis=0)
        return np.linalg.norm(face - r["pin"])

    return min(valid, key=central)
