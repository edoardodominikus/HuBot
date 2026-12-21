"""Recalibrate the fixed D435i against the printed ArUco marker and optionally adopt it.

Steps
1. Refuse to start if another process may own the camera (play_table, preview).
2. Optionally export fresh factory RGB and depth geometry (needs pyrealsense2).
3. Measure the camera pose with scripts/d435i_table_pose.py into a NEW folder.
4. Compare with the pose that configs/stand_setup.json uses now.
5. Only with --activate: back up stand_setup.json and point table_calibration at
   the new marker_pose.json. Nothing is overwritten, old files stay on disk.

This never moves a motor. Run with both arms stationary and torque off.
Example:
  .venv/bin/python scripts/recalibrate_d435i.py
  .venv/bin/python scripts/recalibrate_d435i.py --activate
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "configs/stand_setup.json"
BUSY = ("play_table.py", "d435i_preview.py", "d435i_table_pose.py", "camera_view.py",
        "camera_feeds.py", "capture_yolo_dataset.py")
# Largest change that is accepted without --force. Bigger means the mount moved.
MAX_SHIFT_MM = 15.0
MAX_ANGLE_DEG = 1.5
MAX_RMS_PX = 0.5


def busy_processes():
    out = subprocess.run(["pgrep", "-af", "|".join(BUSY)], capture_output=True, text=True).stdout
    me = str(Path(__file__).name)
    return [l for l in out.splitlines() if me not in l and "pgrep" not in l]


def load_pose(path):
    """Older pose files lack the table fields, so derive them the same way d435i_table_pose does."""
    d = json.loads(Path(path).read_text())
    to_marker = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    xyz = to_marker.T @ np.array(d["camera_position_in_marker_m"], float) * 1000
    forward = (np.array(d["marker_to_camera_rotation"], float) @ to_marker)[2]
    down = float(np.degrees(np.arcsin(np.clip(-forward[2], -1, 1))))
    yaw = float(np.degrees(np.arctan2(forward[1], forward[0])))
    return xyz, down, yaw, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--plain-marker", action="store_true",
                    help="Marker is not on the printed grid sheet (default assumes the printed grid)")
    ap.add_argument("--marker-mm", type=float, default=96.0)
    ap.add_argument("--activate", action="store_true",
                    help="Adopt the new pose in configs/stand_setup.json after the checks pass")
    ap.add_argument("--force", action="store_true", help="Adopt even if the change is larger than usual")
    ap.add_argument("--export-factory", action="store_true",
                    help="Also export fresh factory geometry (needs a Python with pyrealsense2)")
    ap.add_argument("--rs-python", default=sys.executable,
                    help="Python that can import pyrealsense2 for --export-factory")
    ap.add_argument("--use-existing", type=Path,
                    help="Skip the capture and judge/adopt an existing marker_pose.json")
    a = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if a.use_existing:
        new_path = a.use_existing.resolve()
    else:
        if busy := busy_processes():
            sys.exit("Another process may hold the camera. Stop it with Ctrl+C first:\n" + "\n".join(busy))
        if a.export_factory:
            out = ROOT / f"outputs/integration/d435i_factory_{stamp}.json"
            subprocess.run([a.rs_python, "-m", "scripts.d435i_registration", str(out)], cwd=ROOT, check=True)
            print(f"Factory geometry saved to {out}")
        folder = ROOT / "outputs/lack_d435i" / f"table_{stamp}"
        cmd = [sys.executable, str(ROOT / "scripts/d435i_table_pose.py"), "--saved-intrinsics",
               "--marker-mm", str(a.marker_mm), "--output-dir", str(folder)]
        if not a.plain_marker:
            cmd.append("--printed-grid")
        print("Keep the table clear and the marker fully visible. Capturing...")
        subprocess.run(cmd, cwd=ROOT, check=True)
        new_path = folder / "marker_pose.json"

    setup = json.loads(SETUP.read_text())
    old_path = ROOT / setup["table_calibration"]
    new_xyz, new_down, new_yaw, new = load_pose(new_path)
    old_xyz, old_down, old_yaw, _ = load_pose(old_path)
    # The December reference pose differs in the old file only by the marker position.
    shift = float(np.linalg.norm(new_xyz - old_xyz))
    d_down, d_yaw = new_down - old_down, new_yaw - old_yaw

    print(f"\nNew pose   {new_path.relative_to(ROOT)}")
    print(f"Old pose   {old_path.relative_to(ROOT)}")
    print(f"Camera XYZ (mm)  old {np.round(old_xyz, 1)}  new {np.round(new_xyz, 1)}")
    print(f"Shift {shift:.1f} mm, down {d_down:+.2f} deg, yaw {d_yaw:+.2f} deg")
    print(f"Marker RMS {new['reprojection_rms_px']:.3f} px over {new['sample_count']} frames")
    print(f"Overlay: {new_path.parent / 'overlay.png'}  (yellow table outline must sit on the table)")

    problems = []
    if new["reprojection_rms_px"] > MAX_RMS_PX:
        problems.append(f"marker RMS above {MAX_RMS_PX} px")
    if shift > MAX_SHIFT_MM:
        problems.append(f"camera moved more than {MAX_SHIFT_MM} mm")
    if max(abs(d_down), abs(d_yaw)) > MAX_ANGLE_DEG:
        problems.append(f"camera turned more than {MAX_ANGLE_DEG} deg")
    for p in problems:
        print("WARNING:", p)

    if not a.activate:
        print("\nNot adopted. Check overlay.png, then rerun with --activate "
              f"--use-existing {new_path.relative_to(ROOT)}")
        return
    if problems and not a.force:
        sys.exit("Refusing to adopt. Check the camera mount, or use --force if the move was intended.")

    backup = SETUP.with_name(f"stand_setup.json.bak-{stamp}")
    shutil.copy2(SETUP, backup)
    setup["table_calibration"] = str(new_path.relative_to(ROOT))
    setup["note"] = (setup.get("note", "") + f" Camera pose recalibrated {stamp}.").strip()
    tmp = SETUP.with_suffix(".tmp")
    tmp.write_text(json.dumps(setup, indent=2) + "\n")
    tmp.replace(SETUP)
    print(f"\nAdopted. stand_setup.json backup: {backup.name}")
    print("Use this pose in play_table:\n  --pose", setup["table_calibration"])
    print("Also pass it where you currently pass the old marker_pose.json "
          "(--pickup-check, commands in command.txt). arm_offset_verified stays false until checked.")


if __name__ == "__main__":
    main()
