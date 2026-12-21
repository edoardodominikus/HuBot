"""Run the reviewed calibration sweep on the REAL arm (one supervised start, then automatic).

  .venv/bin/python -m scripts.run_calibration --arm right --plan outputs/calibration/right/plan_<sha>.json

Close the dashboard first (it holds the cameras and the motor bus). The plan must have passed
scripts/calib_plan_check.py and must not have changed since. The other arm must be at rest.

Window keys: c start, SPACE stop (the arm holds), h return to rest, r release torque (support the arm first),
q quit when torque is off. Frames and joint readings go to <runs_dir>/<stamp>-dry/ (configs/storage.json);
fit them with:  PYTHONPATH=src:. python -m scripts.calib_balanced --arm left <that folder>
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

BUSY = "arm_server|move_pose|stand_tile|grasp_tile|stream_motion|stream_air|jog_panel|manual_joint_control|lerobot|play_table"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=("left", "right"))
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--start-at", type=int, default=0, help="resume at this pose index (low poses only)")
    a = ap.parse_args()
    if "connected_sim" in sys.modules or "scripts.connected_sim" in sys.modules:
        sys.exit("refusing: the simulator is loaded in this process")
    busy = subprocess.run(["pgrep", "-af", BUSY], capture_output=True, text=True).stdout.strip().splitlines()
    busy = [b for b in busy if "run_calibration" not in b and "pgrep" not in b]
    if busy:
        sys.exit("refusing: another camera or arm process is running (close the dashboard first):\n  " + "\n  ".join(busy))
    from camera_feeds import overhead_feed, wrist_feed
    from real_arm_model import RealArmModel

    import scripts.calib_sweep as csw
    model = RealArmModel(arm=a.arm)
    survey = json.loads((ROOT / "outputs/integration/survey.json").read_text())
    plan = csw.load_plan(a.plan, model, survey.get("calibration"))   # refuses edited / unreviewed / other model
    try:
        csw.check_start_at(plan["poses"], a.start_at)
    except ValueError as exc:
        sys.exit(f"refusing: {exc}")
    setup = json.loads((ROOT / "configs/stand_setup.json").read_text())
    feeds = (overhead_feed(), wrist_feed(setup[f"{a.arm}_wrist_camera"]))
    args = SimpleNamespace(dry_run=True, auto=True, arm=a.arm, selected=None, place_mm=None, tile_width=22.0,
                           start_at=a.start_at)
    job = csw.CalibSweep(args, model, feeds, plan)
    job.survey_id = survey.get("calibration")
    job.start()
    win = f"Calibration sweep {a.arm} (c start, SPACE stop, h return, r release, q quit)"
    try:
        while True:
            f, _ = feeds[1].get()
            img = np.zeros((720, 1280, 3), np.uint8) if f is None else f.copy()
            cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(img, str(job.status)[:110], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(img, (job.prompt or "")[:110], (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.imshow(win, img)
            k = cv2.waitKey(30) & 0xFF
            if k == ord(" "):
                job.request_stop()
            elif k in (ord("c"), ord("r"), ord("h")):
                job.keys.put(chr(k))
            elif k in (ord("q"), 27) and not job.torque_on:
                break
            if job.finished and not job.torque_on and k == ord("q"):
                break
    finally:
        if job.torque_on:
            print("Window closed with torque on: stopping. Support the arm.", flush=True)
            job.request_stop()
        for f in feeds:
            f.stop()
        cv2.destroyAllWindows()
        if job.client is not None:
            job.client.close()
        print(f"Run folder: {job.out}")


if __name__ == "__main__":
    main()
