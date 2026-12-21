"""Camera dashboard planning. Only diagnostic poses, never a motor transport."""

import threading
import time
from collections import OrderedDict

import numpy as np

from scripts.pin_target import pickup_candidate


def solve(
    model, start, center, yaw, width, sign, destination, hover_mm=80, *, trace=None, approach_only=False
):
    """Screen a fixed jaw approach, vertical lift and optional placement."""
    axis = np.deg2rad(yaw + (90 if width == 22 else 0))
    direction = sign * np.array([np.cos(axis), np.sin(axis)])
    jaw = center.copy()
    jaw[:2] -= direction * (width / 2 + 6)
    jaw[2] -= 7
    from scipy.optimize import least_squares

    limits = model.limits()

    def signed_pose(point, previous):
        # The fixed and moving jaws are not interchangeable. A half turn
        # changes which side of the tile receives the fixed fingertip.
        goal = point / 1000
        seed, _, _ = model.ik(goal, previous[4], previous)

        def objective(q):
            return np.r_[
                100 * (model.tip(q) - goal),
                0.3 * (model.finger_dir(q) - [0, 0, -1]),
                model.closing_dir(q)[:2] - direction,
            ]

        trials = []
        for roll_seed in (seed[4], *limits[4]):
            initial = np.clip(np.r_[seed[:4], roll_seed], limits[:, 0], limits[:, 1])
            fit = least_squares(
                objective, initial, bounds=(limits[:, 0], limits[:, 1]), max_nfev=60
            )
            if fit.success:
                trials.append(fit)
        if not trials:
            raise ValueError("No converged signed jaw pose")
        q = min(trials, key=lambda fit: fit.cost).x
        return (
            q,
            np.linalg.norm(model.tip(q) - goal),
            np.degrees(np.arccos(np.clip(-model.finger_dir(q)[2], -1, 1))),
        )

    stages = [
        ("Approach", jaw + [0, 0, hover_mm + 7]),
        ("Grab", jaw),
        ("Lift", jaw + [0, 0, hover_mm + 7]),
    ]
    if approach_only:
        stages = stages[:1]
    elif destination is not None:
        goal = jaw.copy()
        goal[:2] += destination[:2] - center[:2]
        goal[2] = 7
        stages.extend(
            [
                ("Transport", goal + [0, 0, jaw[2] + hover_mm]),
                ("Place", goal),
                ("Retract", goal + [0, 0, hover_mm + 7]),
            ]
        )
    previous = start
    problems = set()
    metrics = []
    path = []
    for name, point in stages:
        q, err, tilt = signed_pose(point, previous)
        angle = float(
            np.degrees(np.arccos(np.clip(direction @ model.closing_dir(q)[:2], -1, 1)))
        )
        if not np.isfinite([err, tilt, angle, *q]).all():
            raise ValueError("Nonfinite model result")
        model.raw(q)
        if err > 0.004:
            problems.add("IK error above 4 mm")
        if tilt > 30:
            problems.add("Finger tilt above 30°")
        if angle > 5:
            problems.add("Jaw direction mismatch above 5°")
        tip, link = model.path_minima(previous, q)
        if link < 0.060 or tip < (0.040 if name in ("Approach", "Transport") else 0.0):
            problems.add("Table clearance check failed")
        samples = np.linspace(previous, q, 21)
        if name in ("Grab", "Lift", "Place", "Retract"):
            # Check the full vertical segment. A straight joint interpolation
            # can swing the tip sideways even when both endpoints fit.
            mid, mid_err, _ = signed_pose(
                (point + stages[len(path) - 1][1]) / 2, previous
            )
            model.raw(mid)
            samples = np.vstack(
                [np.linspace(previous, mid, 11), np.linspace(mid, q, 11)[1:]]
            )
            for t in samples:
                tilt = max(
                    tilt,
                    float(
                        np.degrees(np.arccos(np.clip(-model.finger_dir(t)[2], -1, 1)))
                    ),
                )
                angle = max(
                    angle,
                    float(
                        np.degrees(
                            np.arccos(
                                np.clip(direction @ model.closing_dir(t)[:2], -1, 1)
                            )
                        )
                    ),
                )
                if model.lowest_link(t) < 0.060 or model.tip(t)[2] < 0:
                    problems.add("Table clearance check failed")
            if tilt > 30:
                problems.add("Finger tilt above 30°")
            if angle > 5:
                problems.add("Jaw direction mismatch above 5°")
            err = max(err, mid_err)
            if err > 0.004:
                problems.add("IK error above 4 mm")
        pts = np.array([model.tip(t) * 1000 for t in samples])
        if (
            name in ("Grab", "Lift", "Place", "Retract")
            and np.max(np.linalg.norm(pts[:, :2] - point[:2], axis=1)) > 3
        ):
            problems.add("Vertical path drifts over 3 mm")
        path.append(dict(stage=name, xyz=pts.round(2).tolist()))
        if trace is not None:
            trace.append((name, samples.copy()))
        metrics.append([err * 1000, tilt, angle])
        previous = q
    worst = np.max(metrics, axis=0)
    return dict(
        width=width,
        hover_mm=hover_mm,
        blocks=sorted(problems),
        worst=worst.round(2).tolist(),
        path=path,
    )


def check_joint_map(arm, snapshot, mapping, calibration):
    import hashlib
    import json

    key = hashlib.sha256(calibration).hexdigest()
    if snapshot.get("calibration_sha256") != key:
        raise ValueError(f"{arm} needs a fresh joint audit after calibration")
    for field in ("calibration_sha256", "servo_calibration_sha256"):
        if mapping.get(field) and mapping[field] != key:
            raise ValueError(f"{arm} needs a new wrist joint map after calibration")
    for name, joint in json.loads(calibration).items():
        if any(mapping["joints"][name][k] != joint[k] for k in ("range_min", "range_max")):
            raise ValueError(f"{arm} needs a new wrist joint map after calibration")


def read_calibration(arm):
    from scripts.real_arm_model import WS

    return (WS / f"configs/calibration/so101_{arm}.json").read_bytes()


def plan(check, snapshot, observation, arm, grip, drop):
    import yaml

    from scripts.real_arm_model import RealArmModel

    model = RealArmModel(arm=arm)
    check_joint_map(arm, snapshot[arm], yaml.safe_load(model.map_path.read_text()), read_calibration(arm))

    candidate = pickup_candidate(observation, check.survey, arm)
    g = observation["geometry"]
    center = np.asarray(g["center_mm"], float)
    base = np.asarray(check.survey["arms"][arm]["nominal_table_from_base"])
    if not np.allclose(base[:3, :3], np.eye(3)):
        raise ValueError("Unsupported nominal base orientation")
    if not model.calibration_file:
        model.base = base[:3, 3] / 1000
    start = model.q(snapshot[arm]["positions"])
    dest = None if drop is None else check.s.plane([drop], 0)[0]
    if dest is not None and (
        max(abs(dest[:2])) > 250 or np.linalg.norm(dest[:2] - center[:2]) < 40
    ):
        raise ValueError("Choose a table destination away from the edge and source")

    def rank(row):
        return (row["obstructed"], len(row["blocks"]), row["worst"][2], row["worst"][1])

    options = []
    for sweep in g["finger_sweeps"]:
        width = sweep["width_mm"]
        if grip != "auto" and grip != str(width):
            continue
        trials = []
        for sign in (-1, 1):
            variants = []
            for hover in (80, 65, 45):
                try:
                    trial = solve(
                        model, start, center, g["yaw_deg"], width, sign, dest, hover
                    )
                except ValueError:
                    continue
                variants.append(trial)
                if not trial["blocks"]:
                    break
            if not variants:
                continue
            row = min(
                variants, key=lambda v: (len(v["blocks"]), v["worst"][2], v["worst"][1])
            )
            row["jaw_sign"] = sign
            row["obstructed"] = any(
                t["status"] == "obstruction" for t in sweep["tips"]
            ) or (width == 22 and any(p["obstruction"] for p in g["neighbor_probes"]))
            if row["obstructed"]:
                row["blocks"].append("Possible finger overlap")
            if any(t["status"] == "unknown" for t in sweep["tips"]):
                row["blocks"].append("Incomplete depth coverage")
            trials.append(row)
        if trials:
            options.append(min(trials, key=rank))
    if not options:
        raise ValueError("No converged trajectory for the requested grip")
    best = min(options, key=rank)
    for leg in best["path"]:
        leg["uv"] = check.s.project(leg["xyz"]).round(1).tolist()
    blocks = list(
        dict.fromkeys(
            [
                *snapshot[arm]["blocks"],
                *best["blocks"],
                ("Fitted base and wrist. Independent TCP accuracy unverified"
                 if model.calibration_file else "Nominal base and wrist transforms only"),
                "Preview uses saved joints. Independent stop and motion authorization unverified",
                "Full path and neighboring tiles not verified",
            ]
        )
    )
    if dest is not None:
        blocks.append("Destination occupancy unverified")
    return dict(
        arm=arm,
        target_id=candidate["target_id"],
        map_file=str(model.map_path),
        base_mm=(model.base * 1000).tolist(),
        survey=check.s.version,
        stamp_ns=observation.get("rgb_ns"),
        motion_allowed=False,
        blocks=blocks,
        selected=best["width"],
        path=best["path"],
        drop=drop,
        center=center.tolist(),
        alternatives=[{k: v for k, v in o.items() if k != "path"} for o in options],
    )


class PlanningDesk:
    """Bind a plan to an actual selection, then measure it again."""

    def __init__(self):
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.busy = threading.Lock()

    def remember(self, row):
        if not row.get("geometry"):
            return
        with self.lock:
            self.cache[row["target_id"]] = {
                k: row[k]
                for k in (
                    "geometry",
                    "pin",
                    "expected_mm",
                    "rgb_ns",
                    "pose",
                    "registration",
                )
            }
            while len(self.cache) > 32:
                self.cache.popitem(last=False)

    def request(self, server, body):
        if not isinstance(body, dict) or set(body) != {"target", "arm", "grip", "drop"}:
            raise ValueError(
                "Expected a selected target, arm, grip and optional destination"
            )
        key, arm, grip, drop = (body[k] for k in ("target", "arm", "grip", "drop"))
        if (
            not isinstance(key, str)
            or arm not in ("left", "right")
            or grip not in ("auto", "22", "30")
        ):
            raise ValueError("Invalid selection")
        if drop is not None and not (
            isinstance(drop, list)
            and len(drop) == 2
            and all(
                type(v) is int and 0 <= v < lim for v, lim in zip(drop, (1280, 720))
            )
        ):
            raise ValueError("Invalid destination pixel")
        with self.lock:
            old = self.cache.get(key)
        if not old or not 0 <= time.monotonic_ns() - old["rgb_ns"] < 60_000_000_000:
            raise ValueError("Select a fresh target")
        if not self.busy.acquire(False):
            raise ValueError("Planner busy")
        try:
            check = server.pickup_check
            layer = "upper" if old["expected_mm"] == 28 else "lower"
            row = check.live(server.feeds, tuple(old["pin"]), layer)
            if "geometry" not in row:
                raise ValueError(row.get("geometry_block", row["reason"]))
            if (
                row["pose"] != old["pose"]
                or row["registration"] != old["registration"]
                or row["rgb_ns"] <= old["rgb_ns"]
            ):
                raise ValueError("Camera changed or no newer observation")
            before, after = old["geometry"], row["geometry"]
            if (
                np.linalg.norm(np.subtract(before["center_mm"], after["center_mm"])) > 5
                or abs((before["yaw_deg"] - after["yaw_deg"] + 90) % 180 - 90) > 12
            ):
                raise ValueError("Tile moved or geometry is unstable. Select again")
            result = plan(check, server.arm_snapshot, row, arm, grip, drop)
            return dict(result, jpeg=row["jpeg"], selection=key, skew_ms=row["skew_ms"])
        finally:
            self.busy.release()
