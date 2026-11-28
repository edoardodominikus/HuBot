"""Read-only joint stream for other programs: one JSON line of raw positions per tick.

Refuses to start unless torque is off on all six motors. Never writes a motor
register. Stops when stdin closes or on Ctrl+C.
"""

import argparse
import json
import select
import sys
import time

from common import add_arm_argument, open_bus, read_status, select_arm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arm_argument(p)
    p.add_argument("--port")
    p.add_argument("--hz", type=float, default=10.0)
    a = p.parse_args()
    select_arm(a.arm)
    if not 0 < a.hz <= 20:
        p.error("Use 0 < hz <= 20")
    bus = open_bus(a.port)
    try:
        torque = {n: read_status(bus, n, "Torque_Enable") for n in bus.motors}
        if any(torque.values()):
            print(json.dumps({"error": f"torque enabled on {[n for n, v in torque.items() if v]}"}), flush=True)
            return 2
        print(json.dumps({"ready": True, "torque": torque}), flush=True)
        while True:
            tick = time.monotonic()
            raw = {n: read_status(bus, n, "Present_Position") for n in bus.motors}
            print(json.dumps({"t": time.monotonic(), "raw": raw}), flush=True)
            # Parent closing our stdin is the stop signal.
            if select.select([sys.stdin], [], [], 0)[0] and not sys.stdin.readline():
                break
            time.sleep(max(0.0, 1 / a.hz - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1
    finally:
        bus.disconnect(disable_torque=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
