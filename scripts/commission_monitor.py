"""Local passive setup display. No motor commands, no authority to approve a pose."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.check_arm_start import WS
from scripts.execution_supervisor import Supervisor, JOINTS
from scripts.joint_feedback import JointFeedback


def bounds(audit, recovery):
    if audit["calibration_sha256"] != recovery["calibration_sha256"]:
        raise ValueError("Recovery and motor audit are for different calibrations")
    result = {}
    for j in JOINTS:
        lo, hi = audit["limits"][j]
        info = recovery["joints"][j]
        motor = audit["motors"][j]
        if (
            info["new_range"]
            != [motor["Min_Position_Limit"], motor["Max_Position_Limit"]]
            or motor["Homing_Offset"] != info["new_offset"]
        ):
            raise ValueError("Motor range or offset mismatch")
        # The recovery report already translated the original approved ranges.
        # An active narrowed profile must never have its offsets applied twice.
        old_overlap_lo, old_overlap_hi = info["overlap"]
        margin = 0 if j == "gripper" else 30
        low = max(lo, old_overlap_lo, info["new_range"][0]) + margin
        high = min(hi, old_overlap_hi, info["new_range"][1]) - margin
        if low >= high:
            raise ValueError("No continuous overlap")
        result[j] = low, high
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("recovery", type=Path)
    args = parser.parse_args()
    a = json.loads((args.audit / "right.json").read_text())
    if (
        hashlib.sha256(
            (WS / "configs/calibration/so101_right.json").read_bytes()
        ).hexdigest()
        != a["calibration_sha256"]
    ):
        raise ValueError("Calibration changed")
    limits = bounds(a, json.loads(args.recovery.read_text()))
    folder = args.audit / f"support_{time.time_ns()}"
    folder.mkdir()
    print(folder, flush=True)
    s = Supervisor(folder / "events.jsonl")
    reader = JointFeedback(s, args.audit, folder)
    window = "Right arm | READ ONLY | Q to close"
    history = deque(maxlen=25)
    deadline = time.monotonic() + 600
    try:
        while time.monotonic() < deadline:
            canvas = np.zeros((510, 860, 3), dtype=np.uint8)

            def line(y, msg, ok=True):
                cv2.putText(
                    canvas,
                    msg,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (205, 235, 235) if ok else (30, 160, 255),
                    2,
                    cv2.LINE_AA,
                )

            line(35, "RIGHT ARM    |    READ ONLY    |    NO MOTION AUTHORITY")
            line(72, "Encoder overlap only. No target pose. Support arm. Never force.")
            row = s.status()["joints"].get("right")
            if reader.errors:
                raise RuntimeError(str(reader.errors))
            if not row or row["age_ms"] > 350:
                history.clear()
                line(165, "Waiting for fresh readings. Do not reposition.", False)
            else:
                pos = row["positions"]
                if not history or row["stamp_ns"] > history[-1][0]:
                    history.append((row["stamp_ns"], [pos[j] for j in JOINTS]))
                line(
                    120,
                    "Joint                       Current           Overlap              Status",
                )
                for i, (j, (lo, hi)) in enumerate(limits.items()):
                    v = pos[j]
                    y = 163 + 41 * i
                    ok = lo <= v <= hi
                    line(y, j, ok)
                    for x, label in [
                        (270, str(v)),
                        (450, f"{lo} ... {hi}"),
                        (690, "inside" if ok else "outside"),
                    ]:
                        cv2.putText(
                            canvas,
                            label,
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (160, 230, 175) if ok else (30, 160, 255),
                            2,
                            cv2.LINE_AA,
                        )
                stable = (
                    history[-1][0] - history[0][0] >= 2_000_000_000
                    and np.ptp([r[1] for r in history], axis=0).max() <= 3
                )
                line(435, f"Age {row['age_ms']} ms     Stable for 2 seconds: {stable}")
            line(485, "Q closes monitor. No motor control or automatic start.")
            cv2.imshow(window, canvas)
            if (
                cv2.waitKey(75) & 255 in (27, ord("q"))
                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    finally:
        reader.close()
        s.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
