"""Build a LeRobot dataset from MahjongBot raw episodes (stand_tile.py --record).

    ./scripts/run.sh python scripts/build_lerobot_dataset.py --out /mnt/hdd/mahjongbot/datasets/stand_tile_v1
    ./scripts/run.sh python scripts/build_lerobot_dataset.py --out ... --dry-run     # check episodes only

Reads every <runs>/<run>/episode/episode.json (default runs folder /mnt/hdd/mahjongbot/grasp_runs), and every
<runs>/<run>/episodes/<n>_<kind>/episode.json (several episodes in one run: flip_tile.py --loop; each carries its own
time window instead of the run's torque-on window). --task keeps only episodes whose instruction contains that text.
Only episodes labelled successful are used unless --include-failed. Each episode is cut to the
time between torque on ("enable") and torque off ("release") from the run's events.json, then
sampled at --fps on the shared time.monotonic() clock:

  observation.state  present position of the 6 joints, linearly interpolated between the server's reads
  action             the goal the server had commanded at that instant (held until the next command)
  observation.images.<camera>   the latest frame captured at or before that instant (never a later one)

Units follow LeRobot's so101_follower defaults: arm joints -100..100 over the calibrated range
(MotorNormMode.RANGE_M100_100), gripper 0..100 (RANGE_0_100), from configs/calibration/so101_left.json.
The raw episodes are the source of truth; the dataset is rebuilt from them (--overwrite replaces it).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ["wrist_left", "overhead", "wrist_right"]
RUNS = Path("/mnt/hdd/mahjongbot/grasp_runs")


# Pure helpers (tested without LeRobot) ------------------------------------------------------------
def normalize(raw, cal):
    """raw (n, 6) servo counts -> LeRobot so101 units (arm -100..100, gripper 0..100)."""
    out = np.empty_like(raw, dtype=np.float64)
    for i, j in enumerate(JOINTS):
        lo, hi = cal[j]["range_min"], cal[j]["range_max"]
        f = (np.clip(raw[:, i], lo, hi) - lo) / (hi - lo)
        out[:, i] = f * 100 if j == "gripper" else f * 200 - 100
    return out


def window(events):
    """(t_enable, t_release) from events.json, or None if the run never had torque on and off."""
    t0 = next((e["t"] for e in events if (e.get("call") or {}).get("cmd") == "enable" and e["reply"].get("ok")), None)
    t1 = next((e["t"] for e in events if (e.get("call") or {}).get("cmd") == "release"), None)
    return (t0, t1) if t0 is not None and t1 is not None and t1 > t0 else None


def resample(rows, times):
    """rows: arm_state rows [t, src, pos[6], goal[6]] (None = not read / not commanded in that row).
    Returns state (n, 6) interpolated between reads, action (n, 6) commanded goal held from the last command,
    and the largest gap (s) between reads of any joint inside the sampled span."""
    n = len(times)
    state, action = np.empty((n, 6)), np.empty((n, 6))
    gaps = []
    for i in range(6):
        tp = np.array([r[0] for r in rows if r[2][i] is not None])
        vp = np.array([r[2][i] for r in rows if r[2][i] is not None], float)
        if len(tp) == 0:
            raise ValueError(f"no position reads of {JOINTS[i]}")
        state[:, i] = np.interp(times, tp, vp)
        inside = tp[(tp >= times[0]) & (tp <= times[-1])]
        span = np.r_[times[0], inside, times[-1]]
        gaps.append(float(np.diff(span).max()) if len(span) > 1 else 0.0)
        tg = np.array([r[0] for r in rows if r[3][i] is not None])
        vg = np.array([r[3][i] for r in rows if r[3][i] is not None], float)
        if len(tg):
            k = np.searchsorted(tg, times, side="right") - 1          # last command at or before t
            action[:, i] = np.where(k >= 0, vg[np.clip(k, 0, None)], state[:, i])
        else:
            action[:, i] = state[:, i]
    return state, action, max(gaps)


def frame_indices(frame_times, times):
    """Index of the latest frame captured at or before each time (the first frame if none yet)."""
    k = np.searchsorted(np.asarray(frame_times), times, side="right") - 1
    return np.clip(k, 0, len(frame_times) - 1)


def episode_dirs(runs):
    """One-per-run episodes (<run>/episode) and several-per-run ones (<run>/episodes/<n>_<kind>), in time order."""
    dirs = list(runs.glob("*/episode")) + list(runs.glob("*/episodes/*"))
    return sorted(d for d in dirs if (d / "episode.json").exists())


def load_episode(ep_dir, cameras, fps, include_failed=False):
    """Everything needed for one episode, or (None, reason) when it is skipped."""
    meta = json.loads((ep_dir / "episode.json").read_text())
    if meta.get("success") is not True and not include_failed:
        return None, f"success={meta.get('success')} outcome={meta.get('outcome')}"
    if meta.get("window"):
        win = tuple(meta["window"])
    else:
        win = window(json.loads((ep_dir.parent / "events.json").read_text()))
    if win is None:
        return None, "no torque-on/torque-off window in events.json"
    arm_path = ep_dir / "arm_state.json"
    if not arm_path.exists():
        return None, "arm_state.json missing"
    rows = json.loads(arm_path.read_text())["rows"]
    times = np.arange(win[0], win[1], 1.0 / fps)
    if len(times) < fps:
        return None, "shorter than 1 s"
    state, action, gap = resample(rows, times)
    cams = {}
    for c in cameras:
        info = (meta.get("cameras") or {}).get(c)
        if not info or not info.get("frames"):
            return None, f"camera {c} missing"
        ft = json.loads((ep_dir / info["times"]).read_text())
        if ft[0] > times[0] + 1.0 or ft[-1] < times[-1] - 1.0:
            return None, f"camera {c} does not cover the episode"
        cams[c] = {"path": ep_dir / info["file"], "idx": frame_indices(ft, times), "shape": info["shape"]}
    return {"dir": ep_dir, "meta": meta, "times": times, "state": state, "action": action, "gap": gap,
            "cams": cams, "task": meta["task"]}, None


class SeqReader:
    """Reads a video forward only (indices never go back within an episode)."""

    def __init__(self, path):
        import cv2
        self.cv2, self.cap, self.i, self.frame = cv2, cv2.VideoCapture(str(path)), -1, None

    def get(self, idx):
        while self.i < idx:
            ok, f = self.cap.read()
            if not ok:
                break  # a truncated file repeats its last frame
            self.frame, self.i = f, self.i + 1
        return self.frame


# Build ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo-id", default="local/mahjong_stand_tile")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 360], metavar=("W", "H"), help="image size")
    ap.add_argument("--cameras", nargs="+", default=CAMERAS, choices=CAMERAS)
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument("--task", default=None, help="only episodes whose task text contains this (e.g. 'Flip')")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only list and check the episodes")
    ap.add_argument("--arm", choices=("left", "right"), default="left", help="the arm the episodes drove")
    a = ap.parse_args()
    cal_file = f"configs/calibration/so101_{a.arm}.json"
    cal = json.loads((ROOT / cal_file).read_text())
    eps, report = [], []
    for ep_dir in episode_dirs(a.runs):
        if a.task and a.task.lower() not in json.loads((ep_dir / "episode.json").read_text()).get("task", "").lower():
            continue
        try:
            ep, why = load_episode(ep_dir, a.cameras, a.fps, a.include_failed)
        except Exception as exc:
            ep, why = None, f"{type(exc).__name__}: {exc}"
        report.append({"episode": str(ep_dir), "used": ep is not None, "why": why,
                       "frames": None if ep is None else len(ep["times"]),
                       "max_read_gap_s": None if ep is None else round(ep["gap"], 2)})
        name = ep_dir.parent.name if ep_dir.name == "episode" else f"{ep_dir.parent.parent.name}/{ep_dir.name}"
        print(f"{'USE ' if ep else 'skip'} {name}: " +
              (f"{len(ep['times'])} frames ({len(ep['times']) / a.fps:.0f} s), largest gap between arm reads "
               f"{ep['gap']:.2f} s" if ep else why), flush=True)
        if ep:
            eps.append(ep)
    print(f"{len(eps)} episode(s), {sum(len(e['times']) for e in eps)} frames at {a.fps} fps", flush=True)
    if a.dry_run or not eps:
        return
    if a.out.exists():
        if not a.overwrite:
            sys.exit(f"{a.out} exists (use --overwrite to rebuild it from the raw episodes)")
        if not (a.out / "meta/info.json").exists():
            sys.exit(f"{a.out} does not look like a LeRobot dataset; not deleting it")
        shutil.rmtree(a.out)
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    w, h = a.size
    names = [f"{j}.pos" for j in JOINTS]
    features = {"observation.state": {"dtype": "float32", "shape": (6,), "names": names},
                "action": {"dtype": "float32", "shape": (6,), "names": names}}
    for c in a.cameras:
        features[f"observation.images.{c}"] = {"dtype": "video", "shape": (h, w, 3),
                                               "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(a.repo_id, a.fps, features, root=a.out, robot_type="so101_follower", use_videos=True)
    for n, ep in enumerate(eps):
        state, action = normalize(ep["state"], cal).astype(np.float32), normalize(ep["action"], cal).astype(np.float32)
        readers = {c: SeqReader(v["path"]) for c, v in ep["cams"].items()}
        for k in range(len(ep["times"])):
            frame = {"observation.state": state[k], "action": action[k], "task": ep["task"]}
            for c, v in ep["cams"].items():
                img = readers[c].get(int(v["idx"][k]))
                frame[f"observation.images.{c}"] = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                                                                cv2.COLOR_BGR2RGB)
            ds.add_frame(frame)
        ds.save_episode()
        print(f"saved episode {n + 1}/{len(eps)}: {ep['dir'].parent.name}", flush=True)
    ds.finalize()
    (a.out / "mahjongbot_sources.json").write_text(json.dumps(
        {"fps": a.fps, "size": a.size, "cameras": a.cameras, "units": "so101 RANGE_M100_100 arm / RANGE_0_100 gripper",
         "calibration": cal_file, "episodes": report}, indent=1) + "\n")
    print(f"Dataset: {a.out}", flush=True)


if __name__ == "__main__":
    main()
