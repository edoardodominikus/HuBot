"""Read only sustained camera checks. Stop other camera clients first."""

import argparse
import json
import time

from scripts.physical_session import devices
from scripts.player_debug import sources


def sample(feeds, seconds):
    for feed in feeds.values():
        if not feed.ready.wait(14):
            break
    start = time.monotonic()
    initial = {k: f.frames for k, f in feeds.items()}
    worst = dict.fromkeys(feeds, 0.0)
    while time.monotonic() - start < seconds:
        for key, feed in feeds.items():
            with feed.lock:
                age = time.monotonic() - max(feed.t, start)
                worst[key] = max(age, worst[key])
        time.sleep(0.05)
    elapsed = time.monotonic() - start
    result = {}
    for key, feed in feeds.items():
        with feed.lock:
            fps = (feed.frames - initial[key]) / elapsed
            result[key] = dict(
                measured_fps=round(fps, 1),
                max_age_ms=round(worst[key] * 1000),
                attempts=feed.attempt,
                error=feed.error,
                sustained=feed.attempt == 1
                and not feed.error
                and worst[key] < 1
                and fps >= 5,
            )
    return result


def probe(mode, fps, seconds):
    print(f"Testing {mode} at {fps} requested fps", flush=True)
    feeds = sources(mode, fps)
    try:
        result = sample(feeds, seconds)
        print(
            json.dumps(dict(mode=mode, requested_fps=fps, results=result)), flush=True
        )
        return all(row["sustained"] for row in result.values())
    finally:
        for f in feeds.values():
            f.stop()
        for f in feeds.values():
            f.thread.join(9)
        if any(f.thread.is_alive() for f in feeds.values()):
            raise RuntimeError("Previous capture has not closed. Stopping probe.")


def main(seconds):
    print(json.dumps(devices()), flush=True)
    for fps in [15, 30]:
        if probe("all", fps, seconds):
            print(f"All feeds sustained. Try --camera-debug --camera-fps {fps}")
            return 0
    for mode in ["rgb", "rgbd", "rgb-wrists", "rgbd-left", "rgbd-right"]:
        probe(mode, 15, seconds)
    print("Neither full profile sustained. Review per-camera rates and errors.")
    return 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=12)
    a = p.parse_args()
    if not 6 <= a.seconds <= 120:
        p.error("Use 6 to 120 seconds per combination")
    raise SystemExit(main(a.seconds))
