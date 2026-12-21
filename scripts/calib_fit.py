"""Fit one arm's model (base, joint zeros, wrist camera mount) to a calibration sweep (scripts/calib_sweep.py).

  PYTHONPATH=src:. python -m scripts.calib_fit RUN_DIR [RUN_DIR ...] [--out DIR]

Observations, in PIXELS (not the layout shift): for each frame the printed layout is lined up in the wrist view
(layout_register) only to associate image points with table points (the 22 mm repeat makes association the main
risk), giving pixel <-> table correspondences on the sheet; ArUco marker corners, when visible, are added as
unambiguous anchors. Frames with weak or ambiguous registration are dropped. Association is redone with each
fitted model (two rounds).

Models, fitted on the 'train' frames only and compared on the independent 'validation' frames:
  M0  the installed model
  M1  base x, y, z + shoulder_pan zero (a base turn about the vertical is the same as a pan zero shift)
  M2  M1 + shoulder_lift, elbow_flex, wrist_flex zeros
  M3  M2 + camera mount rotation and translation (weak prior); the wrist_roll zero stays fixed (camera data
      cannot separate it from the mount rotation about the roll axis)
Robust least squares (soft L1). Reported per model: validation error on the table plane (mean, median, p95,
max, yaw), repeatability (repeat poses), the Jacobian singular values and the strongest parameter correlations.

These are CAMERA POSE metrics: the camera cannot see where the jaw tips are relative to itself, so they are
not gripper accuracy. That needs an independent test (tiles placed on printed cells, measured overhead).
"""

import os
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

from real_arm_model import ARM, CPR, RealArmModel  # noqa: E402
from scripts import layout_register as lr  # noqa: E402
from scripts.calib_sweep import look_at  # noqa: E402

PIX_SIGMA = 2.0          # px, correspondence noise
LOSS_SCALE = 3.0         # px, soft L1 knee
MIN_MARGIN = 0.3         # first round: registration margin against a shift of half a pitch or more
WINDOW_MM = 9.0          # later rounds: the fitted model is close, only shifts this small are considered
                         # (a one-slot alias is 22 mm away; simulator: aliased frames read 18 to 30 mm)
GRID_HALF_MM, GRID_STEP_MM = 35, 10
MOUNT_ROT_SIGMA_DEG, MOUNT_T_SIGMA_MM = 4.0, 12.0
MARKER_HALF_MM = 48.0
MIN_VALIDATION = 5       # held-out readings needed before any model is chosen
MODELS = {
    "M0": [],
    "M1": ["bx", "by", "bz", "z_shoulder_pan"],
    "M2": ["bx", "by", "bz", "z_shoulder_pan", "z_shoulder_lift", "z_elbow_flex", "z_wrist_flex"],
    "M3": ["bx", "by", "bz", "z_shoulder_pan", "z_shoulder_lift", "z_elbow_flex", "z_wrist_flex",
           "mrx", "mry", "mrz", "mtx", "mty", "mtz"],
}
SCALE = dict(bx=1e-3, by=1e-3, bz=1e-3, mtx=1e-3, mty=1e-3, mtz=1e-3, mrx=np.deg2rad(1), mry=np.deg2rad(1),
             mrz=np.deg2rad(1), **{f"z_{j}": 1.0 for j in ARM})   # parameter units: mm, deg, counts


def label_low(frames, m0):
    """Runs before 2026-12-16 12:30 did not log which poses are low: use the installed model's jaw height (low
    poses are planned at 30 to 75 mm, high ones have the whole gripper above 75 mm)."""
    for f in frames:
        if f["low"] is None:
            f["low"] = bool(m0.tip(m0.q(f["raw"]))[2] * 1000 < 77.0)
    return frames


def apply(m0, names, x):
    """A copy of model m0 with the named parameters changed by x (mm, counts, deg)."""
    m = RealArmModel(arm=m0.arm)
    m.base, m.zero, m.mount_R, m.mount_t = m0.base.copy(), m0.zero.copy(), m0.mount_R.copy(), m0.mount_t.copy()
    rv = np.zeros(3)
    for n, v in zip(names, x):
        v = v * SCALE[n]
        if n in ("bx", "by", "bz"):
            m.base["xyz".index(n[1])] += v
        elif n.startswith("z_"):
            m.zero[ARM.index(n[2:])] += v
        elif n in ("mrx", "mry", "mrz"):
            rv["xyz".index(n[2])] = v
        else:
            m.mount_t["xyz".index(n[2])] += v
    if rv.any():
        m.mount_R = m0.mount_R @ Rotation.from_rotvec(rv).as_matrix()
    return m


def load_frames(runs):
    frames = []
    for run in runs:
        run = Path(run)
        ev = json.loads((run / "events.json").read_text())
        roles = {e["calib_pose"]["frame_seq"]: e["calib_pose"] for e in ev if "calib_pose" in e}
        for e in ev:
            f = e.get("frame")
            if f and f["seq"] in roles:
                p = roles[f["seq"]]
                frames.append(dict(run=str(run), file=str(run / f["file"]), raw=f["q_raw"], role=p["role"],
                                   index=p["index"], repeat_of=p.get("repeat_of"), seq=f["seq"],
                                   key=f"{run}#{f['seq']}", low=p.get("low")))
    return frames


def aruco_corners(img):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters()).detectMarkers(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if i == 0:
            cv2.cornerSubPix(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), c.reshape(-1, 1, 2), (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            # marker +Y (image up) = table +x, marker +X = table -y: TL, TR, BR, BL
            h = MARKER_HALF_MM
            table = np.array([[h, h], [h, -h], [-h, -h], [-h, h]]) / 1000
            return c.reshape(4, 2).astype(float), np.c_[table, np.zeros(4)]
    return None


def observe_aruco(model, fr, img):
    """Only the ArUco corners (unambiguous), or None."""
    ar = aruco_corners(img)
    if ar is None:
        return None
    return ar[0], ar[1], np.full(4, 4.0), dict(aruco=True, points=0)


def observe(model, fr, img, window_mm=None):
    """(pixels, table points (m), weight, info) for one frame under the current model, or None.
    window_mm None: any shift, but only with a clear margin; else only shifts within window_mm of zero."""
    q = model.q(fr["raw"])
    la = look_at(model, q)
    if la is None:
        return None
    P = np.asarray(la[0], float)
    reg = lr.register(model, img, q, P)
    H = reg["hypotheses"]
    if window_mm is not None:
        H = [g for g in H if np.hypot(g[2], g[3]) <= window_mm]
    if not H:
        return None
    h = H[0]
    rivals = [g[0] for g in reg["hypotheses"] if np.hypot(g[2] - h[2], g[3] - h[3]) >= lr.HALF_PITCH_MM]
    margin = (min(rivals) - h[0]) if rivals else 9.0
    info = dict(points=h[4], margin=round(float(margin), 3), shift=[h[1], round(h[2], 1), round(h[3], 1)])
    pix, tab = [], []
    if h[4] >= lr.MIN_POINTS and (margin >= MIN_MARGIN or window_mm is not None):
        g = np.arange(-GRID_HALF_MM, GRID_HALF_MM + 1, GRID_STEP_MM)
        pts = np.array([[P[0] + a, P[1] + b] for a in g for b in g])
        uv = model.project(q, np.c_[pts / 1000, np.zeros(len(pts))])
        H_, W_ = img.shape[:2]
        mask = np.full((H_, W_), 255, np.uint8)
        cv2.fillPoly(mask, [model.finger_mask], 0)
        for (u, v), p in zip(uv, pts):
            if 5 <= u < W_ - 5 and 5 <= v < H_ - 5 and mask[int(v), int(u)]:
                pix.append([u, v])
                tab.append([*lr.to_table(h, P, p) / 1000, 0.0])
    ar = aruco_corners(img)
    if ar is not None:
        pix += ar[0].tolist()
        tab += ar[1].tolist()
        info["aruco"] = True
    if not pix:
        return None
    w = np.ones(len(pix))
    if ar is not None:
        w[-4:] = 4.0                    # sub-pixel, unambiguous
    return np.array(pix), np.array(tab), w, info


def residuals(x, names, m0, obs, prior):
    m = apply(m0, names, x)
    out = []
    for fr, (pix, tab, w, _) in obs:
        pred = m.project(m.q(fr["raw"]), tab)
        out.append(((pred - pix) / PIX_SIGMA * np.sqrt(w)[:, None]).ravel())
    if prior:
        sig = dict(mrx=MOUNT_ROT_SIGMA_DEG, mry=MOUNT_ROT_SIGMA_DEG, mrz=MOUNT_ROT_SIGMA_DEG,
                   mtx=MOUNT_T_SIGMA_MM, mty=MOUNT_T_SIGMA_MM, mtz=MOUNT_T_SIGMA_MM)
        out.append(np.array([x[i] / sig[n] for i, n in enumerate(names) if n in sig]))
    return np.concatenate(out)


def table_error(model, fr, img):
    """Validation metric: where the printed layout really is relative to where this model puts it, on the
    table plane around the camera's look-at point (mm) and its turn (deg). Only an unambiguous answer counts:
    a clear margin against shifts half a pitch away (else None: the frame cannot tell)."""
    q = model.q(fr["raw"])
    la = look_at(model, q)
    if la is None:
        return None
    H = lr.register(model, img, q, np.asarray(la[0], float))["hypotheses"]
    if not H or H[0][4] < lr.MIN_POINTS:
        return None
    h = H[0]
    rivals = [g[0] for g in H if np.hypot(g[2] - h[2], g[3] - h[3]) >= lr.HALF_PITCH_MM]
    if rivals and min(rivals) - h[0] < MIN_MARGIN:
        return None
    return float(np.hypot(h[2], h[3])), float(h[1]), np.asarray(la[0], float)


def aruco_error(model, fr, img):
    """Validation metric independent of the print's repeat: ArUco corner reprojection error, converted to mm
    on the table (mean over the 4 corners), or None when the marker is not seen."""
    ar = aruco_corners(img)
    if ar is None:
        return None
    q = model.q(fr["raw"])
    pred = model.project(q, ar[1])
    px = np.linalg.norm(pred - ar[0], axis=1)
    side_px = np.mean([np.linalg.norm(ar[0][i] - ar[0][(i + 1) % 4]) for i in range(4)])
    return float(px.mean() * (2 * MARKER_HALF_MM) / side_px)


def stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), mean=round(float(v.mean()), 2), median=round(float(np.median(v)), 2),
                p95=round(float(np.percentile(v, 95)), 2), max=round(float(v.max()), 2))


def fit(frames, m0, names, rounds=3):
    imgs = {f["key"]: cv2.imread(f["file"]) for f in frames}
    train = [f for f in frames if f["role"] == "train"]
    x = np.zeros(len(names))
    m = m0
    used = []
    # Round 0 (2026-12-15, real right sweep): only the ArUco corners, which cannot alias; the print repeats every
    # 22 mm and high tilted views of it were ambiguous (margins 0.01-0.1). Base + pan zero only, so a few
    # marker views cannot over-fit. Later rounds: the print inside a WINDOW_MM window around the anchored model
    # (a one-slot alias does not fit in it) plus the corners, fitting the full model.
    r = None
    for rnd in range(rounds + 1):
        obs = []
        for f in train:
            if rnd == 0:
                o = observe_aruco(m, f, imgs[f["key"]])
            else:
                o = observe(m, f, imgs[f["key"]], window_mm=WINDOW_MM)
            if o is not None:
                obs.append((f, o))
        used = obs
        if not names:
            break
        nm = [n for n in names if n in MODELS["M1"]] if rnd == 0 else names
        x0 = x[[names.index(n) for n in nm]]
        if len(obs) < 3:
            raise ValueError(f"round {rnd}: only {len(obs)} usable frames")
        r = least_squares(residuals, x0, args=(nm, m0, obs, True), loss="soft_l1", f_scale=LOSS_SCALE / PIX_SIGMA,
                          x_scale=1.0, diff_step=1e-3, max_nfev=200)
        for n, v in zip(nm, r.x):
            x[names.index(n)] = v
        m = apply(m0, names, x)
    diag = None
    if names and r is not None:
        J = r.jac
        s = np.linalg.svd(J, compute_uv=False)
        cov = np.linalg.pinv(J.T @ J)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(sd, sd)
        pairs = sorted(((abs(corr[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))),
                       reverse=True)[:4]
        rms = float(np.sqrt(np.mean(r.fun ** 2)) * PIX_SIGMA)
        diag = dict(singular_values=np.round(s, 2).tolist(), condition=round(float(s[0] / max(s[-1], 1e-9)), 1),
                    param_sd=dict(zip(names, np.round(sd * np.sqrt(np.mean(r.fun ** 2)), 3).tolist())),
                    top_correlations=[(round(c, 3), a, b) for c, a, b in pairs], train_rms_px=round(rms, 2))
    return m, x, used, diag, imgs


def evaluate(m, frames, imgs):
    val = [f for f in frames if f["role"] == "validation"]
    errs, yaws, where, ar = [], [], [], []
    for f in val:
        ar.append(aruco_error(m, f, imgs[f["key"]]))
        e = table_error(m, f, imgs[f["key"]])
        errs.append(None if e is None else e[0])
        yaws.append(None if e is None else abs(e[1]))
        where.append(None if e is None else dict(look_at_mm=e[2].round(0).tolist(), error_mm=round(e[0], 1)))
    rep = []
    by_index = {(f["run"], f["index"]): f for f in frames}
    for f in frames:
        if f["role"] == "repeat" and (f["run"], f["repeat_of"]) in by_index:
            g = by_index[(f["run"], f["repeat_of"])]
            a, b = aruco_error(m, g, imgs[g["key"]]), aruco_error(m, f, imgs[f["key"]])
            if a is None or b is None:
                a, b = table_error(m, g, imgs[g["key"]]), table_error(m, f, imgs[f["key"]])
                a, b = (a and a[0]), (b and b[0])
            if a is not None and b is not None:
                rep.append(abs(a - b))
    return dict(validation_mm=stats(errs), validation_aruco_mm=stats(ar), validation_yaw_deg=stats(yaws),
                repeat_diff_mm=stats(rep),
                per_pose=where)


def low_validation(m, frames, imgs):
    """Held-out grip-height poses: print shift inside the window (the model is anchored; a slot alias is 22 mm away)."""
    out = []
    for f in frames:
        if f["role"] != "validation" or not f.get("low"):
            continue
        q = m.q(f["raw"])
        la = look_at(m, q)
        if la is None:
            continue
        H = [g for g in lr.register(m, imgs[f["key"]], q, np.asarray(la[0], float))["hypotheses"]
             if np.hypot(g[2], g[3]) <= 11.0]
        if H and H[0][4] >= lr.MIN_POINTS:
            out.append(float(np.hypot(H[0][2], H[0][3])))
    return stats(out)


def wall_check(m, runs):
    """Independent real frames over the wall from grasp runs (never fitted): print error near the target (mm)."""
    from scripts.replay_wrist import paired_frames
    out = []
    for run in runs:
        ev = json.loads((Path(run) / "events.json").read_text())
        tgt = next((e["layout_target"] for e in ev if "layout_target" in e), None)
        if tgt is None:
            continue
        for path, q_raw, purpose, exact in paired_frames(Path(run), ev):
            if not Path(path).exists() or "OVERWRITTEN" in purpose:
                continue
            H = lr.register(m, cv2.imread(str(path)), m.q(q_raw), np.asarray(tgt["center_mm"][:2], float))["hypotheses"]
            if H and H[0][4] >= lr.MIN_POINTS:
                out.append(float(np.hypot(H[0][2], H[0][3])))
    return stats(out)


def grip_check(m, runs):
    """Real grips (gripper stalled on a tile): the tile pressed against the FIXED jaw, so its centre is the fixed tip
    plus half the gripped side along the closing direction; compared with the tile centre the slot check placed
    in the table frame (xy, mm). Height: the fixed jaw tip (mm), the point the grasp code drives to about 7 mm.
    Not the modelled moving jaw: at the real 30 mm grip it reads a 24 mm opening (2026-12-16)."""
    out = []
    for run in runs:
        ev = json.loads((Path(run) / "events.json").read_text())
        sc = next((e["slot_check"] for e in ev if "slot_check" in e), None)
        pos = None
        for e in ev:
            r = e.get("reply") or {}
            if isinstance(r.get("pos"), dict) and len(r["pos"]) >= 5:
                pos = r["pos"]
            if sc and "call" in e and e["call"]["cmd"] == "gripper" and r.get("stalled") and r.get("pos", 0) > 1950:
                q = m.q(pos)
                f, mv = m.jaw_tips(q, r["pos"])
                width = next((e2["grip"]["width_mm"] for e2 in ev if "width_mm" in (e2.get("grip") or {})), 30.0)
                u = (mv - f)[:2] / np.linalg.norm((mv - f)[:2])
                mid = f[:2] * 1000 + u * width / 2
                out.append(dict(run=Path(run).name, xy_err_mm=round(float(np.hypot(*(mid[:2] - sc["table_mm"]))), 1),
                                tip_z_mm=round(float(f[2] * 1000), 1)))
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--wall-runs", nargs="*", type=Path, default=[], help="grasp runs over the wall (independent frames)")
    ap.add_argument("--grip-runs", nargs="*", type=Path, default=[], help="grasp runs that gripped a tile (jaw position)")
    a = ap.parse_args()
    frames = load_frames(a.runs)
    ev = json.loads((a.runs[0] / "events.json").read_text())
    arm = a.arm or next(e["calib_plan"]["arm"] for e in ev if "calib_plan" in e)
    m0 = RealArmModel(arm=arm)
    label_low(frames, m0)
    print(f"{arm}: {sum(bool(f['low']) for f in frames)} low poses, "
          f"{sum(bool(f['low']) and f['role'] == 'validation' for f in frames)} of them held out")
    print(f"{arm}: {len(frames)} frames ({sum(f['role'] == 'train' for f in frames)} train, "
          f"{sum(f['role'] == 'validation' for f in frames)} validation, {sum(f['role'] == 'repeat' for f in frames)} repeat)")
    report = dict(arm=arm, runs=[str(r) for r in a.runs], models={})
    best = None
    for name in a.models:
        m, x, used, diag, imgs = fit(frames, m0, MODELS[name])
        ev_ = evaluate(m, frames, imgs)
        params = dict(zip(MODELS[name], np.round(x, 3).tolist()))
        ev_["low_validation_mm"] = low_validation(m, frames, imgs)
        ev_["wall_mm"] = wall_check(m, a.wall_runs)
        ev_["grip"] = grip_check(m, a.grip_runs)
        report["models"][name] = dict(params=params, train_frames_used=len(used), diagnostics=diag, **ev_)
        print(f"   {name} low-pose validation {ev_['low_validation_mm']} | wall {ev_['wall_mm']} | grip {ev_['grip']}", flush=True)
        v = ev_["validation_mm"]
        print(f"{name}: train frames {len(used)} | validation print mm {v} | aruco mm {ev_['validation_aruco_mm']} | "
              f"repeat {ev_['repeat_diff_mm']}\n    params {params}\n    diag {diag and {k: diag[k] for k in ('condition', 'train_rms_px', 'top_correlations')}}",
              flush=True)
    # Choose only on independent evidence, all of it: held-out marker views (>= MIN_VALIDATION) not worse than
    # M0, wall frames not worse than M0, and every real grip with the jaws on the tile (xy <= 5 mm, tip -2..15 mm).
    # Among the models that pass, the lowest wall + held-out error.
    base = report["models"].get("M0", {})
    def score(name):
        r = report["models"][name]
        v, w = r["validation_aruco_mm"], r["wall_mm"]
        if not v or v["n"] < MIN_VALIDATION:
            return None
        if base.get("validation_aruco_mm") and v["median"] > base["validation_aruco_mm"]["median"] + 0.3:
            return None
        if w and base.get("wall_mm") and w["median"] > base["wall_mm"]["median"] + 0.3:
            return None
        if any(g["xy_err_mm"] > 5 or not -2 <= g["tip_z_mm"] <= 15 for g in r["grip"]) or (a.grip_runs and not r["grip"]):
            return None
        lv = r.get("low_validation_mm")
        return (w["median"] if w else 0) + v["median"] + (lv["median"] if lv else 0)
    scored = [(score(n), n) for n in report["models"]]
    scored = [x for x in scored if x[0] is not None]
    if scored:
        n = min(scored)[1]
        p = report["models"][n]["params"]
        best = (n, report["models"][n], apply(m0, list(p), np.array(list(p.values()), float)))
    report["selection"] = dict(scores={n: score(n) for n in report["models"]})
    out = a.out or (a.runs[0] / "fit")
    out.mkdir(parents=True, exist_ok=True)
    report["chosen"] = best[0] if best else None
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    if best and best[0] != "M0":
        m = best[2]
        cand = dict(arm=arm, model=best[0], base_position_m=np.round(m.base, 5).tolist(),
                    joint_zeros_raw=dict(zip(ARM, np.round(m.zero, 2).tolist())),
                    mount_rotvec=np.round(Rotation.from_matrix(m.mount_R).as_rotvec(), 5).tolist(),
                    mount_t_m=np.round(m.mount_t, 5).tolist(), validation_mm=best[1]["validation_mm"],
                    note="CANDIDATE, not installed. Camera pose metrics only; gripper accuracy needs the placement test.")
        (out / "candidate.yaml").write_text(yaml.safe_dump(cand, sort_keys=False))
    print(f"chosen {report['chosen']} -> {out / 'report.json'}")


if __name__ == "__main__":
    main()


def install(candidate_yaml, report_json):
    """Write configs/real_joint_map[_right]_calibrated.yaml from a fitted candidate: the original map with the
    fitted base, joint zeros and camera mount, plus the servo calibration it is valid for. The original map is
    not touched (rollback = delete the calibrated file). Run only after reviewing the validation numbers."""
    import hashlib
    import time
    from real_arm_model import ARM_FILES
    cand = yaml.safe_load(Path(candidate_yaml).read_text())
    arm = cand["arm"]
    orig_path = ROOT / ARM_FILES[arm][0]
    cfg = yaml.safe_load(orig_path.read_text())
    servo = ROOT / cfg["calibration"] if "calibration" in cfg else \
        Path(os.environ.get("SO101_HARDWARE", ROOT / "hardware")) / "configs/calibration" / f"so101_{arm}.json"
    if cfg.get("calibration_sha256") and hashlib.sha256(servo.read_bytes()).hexdigest() != cfg["calibration_sha256"]:
        raise ValueError("the servo calibration changed since the original joint map: recalibrate before installing")
    for j, z in cand["joint_zeros_raw"].items():
        cfg["joints"][j]["raw_at_zero"] = float(z)
    cfg["base_position_m"] = [float(v) for v in cand["base_position_m"]]
    cfg["base_fitted"] = True
    cfg["wrist_camera_mount"]["rotation_correction_rotvec"] = [float(v) for v in cand["mount_rotvec"]]
    cfg["wrist_camera_mount"]["translation_correction_m"] = [float(v) for v in cand["mount_t_m"]]
    cfg["method"] = "automatic calibration sweep (scripts/calib_sweep.py, calib_fit.py)"
    cfg["servo_calibration"] = str(servo)
    cfg["servo_calibration_sha256"] = hashlib.sha256(servo.read_bytes()).hexdigest()
    cfg["calibrated_from"] = str(orig_path)
    cfg["fit"] = dict(model=cand["model"], validation_mm=cand.get("validation_mm"), report=str(report_json),
                      installed=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = ROOT / ARM_FILES[arm][0].replace(".yaml", "_calibrated.yaml")
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out
