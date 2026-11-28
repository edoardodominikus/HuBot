"""Read-only capture of hand-posed reference poses for the real-to-sim joint map.

Torque must already be off on all six motors. This script never writes a motor
register: it only reads Torque_Enable and Present_Position.

Commands at the prompt (millimetres, MahjongBot world frame: origin at the
tabletop centre, +X away from the player, +Y to the player's left, +Z up):

  p X Y Z [note]   fixed-jaw tip touching the world point (X, Y, Z)
  r [note]         roll reference: fingers pointing straight down and the jaw
                   closing direction parallel to the player edge (world Y)
  g closed         gripper jaws fully closed (touching, not squeezed)
  g open           gripper opened to its widest comfortable point
  u                undo the last capture
  q                quit
"""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone

from common import ROOT, add_arm_argument, open_bus, read_status, select_arm

SAMPLES = 15
MAX_SPREAD = 4  # counts; reject if the arm moved while sampling


def capture(bus):
    rows = []
    for _ in range(SAMPLES):
        rows.append({n: read_status(bus, n, "Present_Position") for n in bus.motors})
        time.sleep(0.07)
    spread = {n: max(r[n] for r in rows) - min(r[n] for r in rows) for n in bus.motors}
    median = {n: int(statistics.median(r[n] for r in rows)) for n in bus.motors}
    return median, spread


def parse(line):
    parts = line.split()
    kind = parts[0].lower()
    if kind == "p":
        if len(parts) < 4:
            raise ValueError("Use: p X Y Z [note]  (millimetres)")
        xyz = [float(v) for v in parts[1:4]]
        return {"kind": "point", "world_mm": xyz, "note": " ".join(parts[4:])}
    if kind == "r":
        return {"kind": "roll", "note": " ".join(parts[1:])}
    if kind == "g" and len(parts) == 2 and parts[1] in ("closed", "open"):
        return {"kind": "gripper_" + parts[1]}
    raise ValueError("Unknown command. Use p, r, g closed, g open, u or q.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(p)
    p.add_argument("--port")
    p.add_argument("--output", default=str(ROOT / "diagnostics/reference_poses.jsonl"))
    a = p.parse_args()
    select_arm(a.arm)
    bus = open_bus(a.port)
    try:
        torque = {n: read_status(bus, n, "Torque_Enable") for n in bus.motors}
        if any(torque.values()):
            raise SystemExit(f"Torque is enabled on {[n for n, v in torque.items() if v]}. "
                             "This script only works with every motor passive. Nothing was written.")
        print(__doc__)
        print(f"Appending to {a.output}")
        captured = []
        while True:
            line = input("> ").strip()
            if not line:
                continue
            if line.lower() == "q":
                break
            if line.lower() == "u":
                if captured:
                    captured.pop()
                    _rewrite(a.output, captured)
                    print("Removed the last capture.")
                continue
            try:
                record = parse(line)
            except ValueError as exc:
                print(exc)
                continue
            input("Hold the arm still, then press Enter to sample...")
            raw, spread = capture(bus)
            if max(spread.values()) > MAX_SPREAD:
                print(f"Arm moved during sampling (spread {spread}). Not saved, try again.")
                continue
            record |= {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "raw": raw}
            captured.append(record)
            with open(a.output, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"Saved #{len(captured)}: {record['kind']} {raw}")
    finally:
        bus.disconnect(disable_torque=False)
        print("Bus closed. Torque state was not changed.")


def _rewrite(path, session):
    # Undo only touches records from this session: keep earlier lines intact.
    with open(path) as f:
        lines = f.readlines()
    keep = lines[: len(lines) - len(session) - 1] + [json.dumps(r) + "\n" for r in session]
    with open(path, "w") as f:
        f.writelines(keep)


if __name__ == "__main__":
    main()
