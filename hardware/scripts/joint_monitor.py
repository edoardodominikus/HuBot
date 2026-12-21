"""Read-only raw encoder monitoring. Never enables or disables torque."""
import argparse
import json
import time

from common import add_arm_argument, open_bus, read_status, select_arm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arm_argument(p)
    p.add_argument("--port")
    p.add_argument("--hz", type=float, default=5.0)
    p.add_argument("--seconds", type=float, default=0, help="0 means until Ctrl+C")
    a = p.parse_args()
    select_arm(a.arm)
    if not 0 < a.hz <= 10 or a.seconds < 0:
        p.error("Use 0 < hz <= 10 and seconds >= 0")
    bus = open_bus(a.port)
    start = time.monotonic()
    try:
        while not a.seconds or time.monotonic() - start < a.seconds:
            tick = time.monotonic()
            values = {name: read_status(bus, name, "Present_Position") for name in bus.motors}
            print(json.dumps({"monotonic_ns": time.monotonic_ns(), "position_raw_counts": values}), flush=True)
            time.sleep(max(0, 1 / a.hz - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        print("Monitor stopped. Torque state was not changed.")
    finally:
        bus.disconnect(disable_torque=False)

if __name__ == "__main__":
    main()
