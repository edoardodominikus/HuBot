"""Fit one arm's model from its calibration sweeps: the method that worked on the right arm (2026-12-16).

  PYTHONPATH=src:. python -m scripts.calib_balanced --arm left RUN_DIR [RUN_DIR ...] [--wall-runs GRASP_RUN ...]

What differs from scripts/calib_fit.py (whose fits failed on the real data):
  * ArUco corners lead. Errors are in mm on the marker; each low (grip height) frame adds ONE 4 point vote from the
    printed sheet instead of about 64 print points that outvoted the 4 marker corners.
  * The sheet template is the print that is on the table (connected_wall.TABLE_SHEET).
  * A print vote counts only inside an 11 mm window (a one slot alias is 22 mm away) and with a clear margin.
  * Marker error is 5 fold cross validated with near identical poses kept in one fold; the low validation poses are
    never fitted; --wall-runs frames are never fitted.
It starts from the ORIGINAL joint map, writes report.json and candidate.yaml and never installs anything
(scripts.calib_fit.install, after the operator's OK). Camera metrics: jaw accuracy needs a real grasp.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from real_arm_model import ARM, ARM_FILES, RealArmModel  # noqa: E402

import scripts.calib_fit as cf  # noqa: E402
from scripts import layout_register as lr  # noqa: E402
from scripts.calib_sweep import look_at  # noqa: E402

SETS = {k: cf.MODELS[k] for k in ("M1", "M2", "M3")}
WINDOW_MM, MIN_VOTE_MARGIN, VOTE_WEIGHT = 11.0, 0.2, 0.7
PRIOR = dict(mrx=4.0, mry=4.0, mrz=4.0, mtx=12.0, mty=12.0, mtz=12.0)      # deg, mm
MIN_MARKER_FRAMES, MIN_LOW_VALIDATION = 25, 4


def original_model(arm):
    return RealArmModel(map_path=ROOT / ARM_FILES[arm][0], arm=arm)


def current_model(arm):
    """What the website uses today: the calibrated map if installed, else the original map with the survey base."""
    m = RealArmModel(arm=arm)
    if not m.calibration_file:
        s = json.loads((ROOT / "outputs/integration/survey.json").read_text())
        m.base = np.asarray(s["arms"][arm]["nominal_table_from_base"], float)[:3, 3] / 1000
    return m


def side_px(uv):
    return float(np.mean([np.linalg.norm(uv[i] - uv[(i + 1) % 4]) for i in range(4)]))


def marker_frames(frames, imgs):
    out = []
    for f in frames:
        a = cf.aruco_corners(imgs[f["key"]])
        if a is not None:
            out.append(dict(f, uv=a[0], X=a[1], mm=96.0 / side_px(a[0])))
    return out


def res_mm(m, f):
    return (m.project(m.q(f["raw"]), f["X"]) - f["uv"]) * f["mm"]


def solve(m0, names, marks, votes=(), x0=None):
    def fun(x):
        m = cf.apply(m0, names, x)
        r = [res_mm(m, f).ravel() for f in marks] + [VOTE_WEIGHT * res_mm(m, v).ravel() for v in votes]
        return np.concatenate(r + [np.array([x[i] / PRIOR[n] for i, n in enumerate(names) if n in PRIOR])])
    return least_squares(fun, np.zeros(len(names)) if x0 is None else x0, loss="soft_l1", f_scale=3.0, max_nfev=60).x


def print_shift(m, raw, img, centre=None):
    """(look-at point, q, best windowed hypothesis, margin to the next answer 6 mm away inside the window) or None."""
    q = m.q(raw)
    if centre is None:
        la = look_at(m, q)
        if la is None:
            return None
        centre = la[0]
    P = np.asarray(centre, float)
    H = [g for g in lr.register(m, img, q, P)["hypotheses"] if g[4] >= lr.MIN_POINTS and np.hypot(g[2], g[3]) <= WINDOW_MM]
    if not H:
        return None
    h = H[0]
    far = [g[0] for g in H if np.hypot(g[2] - h[2], g[3] - h[3]) >= 6]
    return P, q, h, (min(far) - h[0]) if far else 9.0


def low_votes(m, low, imgs):
    out = []
    for f in low:
        r = print_shift(m, f["raw"], imgs[f["key"]])
        if r is None or r[3] < MIN_VOTE_MARGIN:
            continue
        P, q, h, _ = r
        g = np.array([[P[0] + a, P[1] + b] for a, b in ((25, 25), (25, -25), (-25, -25), (-25, 25))])
        uv = m.project(q, np.c_[g / 1000, np.zeros(4)])
        X = np.c_[np.array([lr.to_table(h, P, z) for z in g]) / 1000, np.zeros(4)]
        out.append(dict(raw=f["raw"], uv=uv, X=X, mm=50.0 / side_px(uv)))
    return out


def fit(m0, names, marks, low_train, imgs, rounds=4):
    x = solve(m0, names, marks)
    votes = []
    for _ in range(rounds if low_train else 0):
        votes = low_votes(cf.apply(m0, names, x), low_train, imgs)
        x = solve(m0, names, marks, votes, x)
    return cf.apply(m0, names, x), x, len(votes)


def marker_mm(m, f):
    return float(np.linalg.norm(res_mm(m, f), axis=1).mean())


def cross_validate(m0, names, marks, k=5):
    groups = {}
    for i, f in enumerate(marks):
        groups.setdefault(tuple(int(round(f["raw"][j] / 25)) for j in ARM), []).append(i)
    rng = np.random.default_rng(0)
    order = sorted(groups.values(), key=lambda _: rng.random())
    err = np.zeros(len(marks))
    for n in range(k):
        test = [i for g in order[n::k] for i in g]
        m = cf.apply(m0, names, solve(m0, names, [f for i, f in enumerate(marks) if i not in set(test)]))
        for i in test:
            err[i] = marker_mm(m, marks[i])
    return err


def shifts(m, rows):
    """Print error (mm) per (raw, image, centre); a frame with no answer inside the window counts as WINDOW_MM."""
    r = [print_shift(m, raw, img, c) for raw, img, c in rows]
    return [WINDOW_MM if v is None else float(np.hypot(v[2][2], v[2][3])) for v in r]


def wall_rows(runs):
    from scripts.replay_wrist import paired_frames
    rows = []
    for run in runs:
        ev = json.loads((Path(run) / "events.json").read_text())
        tgt = next((e["layout_target"] for e in ev if "layout_target" in e), None)
        if tgt is None:
            continue
        for path, raw, purpose, _ in paired_frames(Path(run), ev):
            if Path(path).exists() and "OVERWRITTEN" not in purpose:
                rows.append((raw, cv2.imread(str(path)), tgt["center_mm"][:2]))
    return rows


def fit_arm(arm, runs, wall_runs=(), progress=True, m0=None, now=None):
    m0, now = m0 or original_model(arm), now or current_model(arm)
    frames = cf.label_low(cf.load_frames(runs), m0)
    imgs = {f["key"]: cv2.imread(f["file"]) for f in frames}
    marks = marker_frames(frames, imgs)
    low_tr = [f for f in frames if f["low"] and f["role"] != "validation"]
    low_va = [(f["raw"], imgs[f["key"]], None) for f in frames if f["low"] and f["role"] == "validation"]
    walls = wall_rows(wall_runs)
    info = dict(frames=len(frames), marker_frames=len(marks), low_train=len(low_tr), low_validation=len(low_va), wall_frames=len(walls))
    if len(marks) < MIN_MARKER_FRAMES:
        raise SystemExit(f"{arm}: only {len(marks)} frames see the marker, need {MIN_MARKER_FRAMES}: {info}")

    def checks(m):
        return dict(low_heldout_mm=cf.stats(shifts(m, low_va)), wall_mm=cf.stats(shifts(m, walls)))
    out = dict(now=dict(marker_mm=cf.stats([marker_mm(now, f) for f in marks]), **checks(now)))
    models = {}
    for i, (name, names) in enumerate(SETS.items(), 1):
        if progress:
            print(f"progress {i}/{len(SETS)}", flush=True)
        m, x, nv = fit(m0, names, marks, low_tr, imgs)
        out[name] = dict(marker_mm=cf.stats(cross_validate(m0, names, marks)), **checks(m), low_votes=nv,
                         params=dict(zip(names, np.round(x, 2).tolist())))
        models[name] = m

    def total(r):
        return sum(r[k]["median"] for k in ("marker_mm", "low_heldout_mm", "wall_mm") if r.get(k))
    best = min(models, key=lambda n: total(out[n]))
    r, o = out[best], out["now"]
    why = [k for k in ("marker_mm", "low_heldout_mm", "wall_mm") if r.get(k) and not r[k]["median"] < o[k]["median"]]
    if len(low_va) < MIN_LOW_VALIDATION:
        why.append(f"only {len(low_va)} held-out low poses (need {MIN_LOW_VALIDATION}): run the low part of the sweep")
    if r.get("low_heldout_mm") and r["low_heldout_mm"]["median"] > 4:
        why.append("held-out low poses still more than 4 mm off")
    return dict(arm=arm, data=info, models=out, best=best, recommend_install=not why, not_recommended_because=why), models[best]


def candidate(arm, rep, m):
    r = rep["models"][rep["best"]]
    return dict(arm=arm, model=f"{rep['best']} balanced (marker corners + one vote per low frame)",
                base_position_m=np.round(m.base, 5).tolist(), joint_zeros_raw=dict(zip(ARM, np.round(m.zero, 2).tolist())),
                mount_rotvec=np.round(Rotation.from_matrix(m.mount_R).as_rotvec(), 5).tolist(),
                mount_t_m=np.round(m.mount_t, 5).tolist(),
                validation_mm={k: r[k] for k in ("marker_mm", "low_heldout_mm", "wall_mm")},
                note="CANDIDATE. Install only after the operator's OK (scripts.calib_fit.install).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--arm", required=True, choices=("left", "right"))
    ap.add_argument("--wall-runs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    for run in a.runs:
        ev = json.loads((run / "events.json").read_text())
        got = next((e["calib_plan"]["arm"] for e in ev if "calib_plan" in e), None)
        if got != a.arm:
            ap.error(f"{run.name} is a {got} arm sweep, not {a.arm}")
    rep, m = fit_arm(a.arm, a.runs, a.wall_runs)
    rep["runs"] = [str(r) for r in a.runs]
    out = a.out or ROOT / f"outputs/calibration/{a.arm}/fit_{a.runs[0].name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    (out / "candidate.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(candidate(a.arm, rep, m), default=float)), sort_keys=False))
    print(rep["data"])
    for n, r in rep["models"].items():
        print(f"{n:4s}" + " | ".join(f"{k[:-3]} median {r[k]['median']} max {r[k]['max']} (n={r[k]['n']})" for k in
                                      ("marker_mm", "low_heldout_mm", "wall_mm") if r.get(k)), r.get("params", ""))
    print("best", rep["best"], "| recommend install:", rep["recommend_install"], rep["not_recommended_because"], "->", out)


if __name__ == "__main__":
    main()
