"""Speed ladder for the fast hu sweep (2026-12-17): one simulated push sweep of the left arm at the given limits,
with the arm modelled as the real one behaved in the air sweeps. Simulator and arm models only, no motors.

    python demos/hu_speed_ladder.py v a servo_cap lag_factor sag_factor row_dx row_dy

The real arm is modelled as: each joint trails its goal (first order, hu_sweep_log.LAG_S, fitted at 100 and 150
counts/s) times lag_factor, it cannot turn faster than SAT x servo_cap (November 2026 air tests: 117 counts/s with
cap 180, 158 with cap 250), and it sags by the measured per tile offset (configs/hu_sweep_sag.json) times sag_factor.
Prints one JSON line: time, the motor server's own trajectory check, the worst tracking error against the server's
stop limit, and how many of the 17 hand tiles end face up in the simulator."""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np                                   # noqa: E402
from pathlib import Path                             # noqa: E402
from types import SimpleNamespace                    # noqa: E402

from scripts import connected_sim as cs, hu_push as hp, hu_sweep as hs, default_pose as dp, grasp_tile as gt  # noqa: E402
from scripts.hu_sweep_log import LAG_S             # noqa: E402
from demos.connected_hu import post_deal             # noqa: E402

SAT = 0.63          # joint top speed / Goal_Speed cap, from the November air tests (117/180 and 158/250)
DT = hs.STREAM_DT


def real_arm(goal, lag_s, top):
    """Joints that trail their goals (first order) and cannot exceed `top` counts/s."""
    out, x, k = np.empty_like(goal), goal[0].copy(), DT / (lag_s + DT)
    for i in range(len(goal)):
        x = x + np.clip(k * (goal[i] - x), -top * DT, top * DT)
        out[i] = x
    return out


def server_check(points, v, a):
    sys.path.insert(0, str(gt.WS / "scripts"))
    import stream_motion as sm
    prof = json.loads((gt.WS / "configs/motion.json").read_text())
    m = sm.Motion.__new__(sm.Motion)
    m.cfg = dict(prof["streaming"], max_speed_raw_per_s=v, max_accel_raw_per_s2=a)
    m.grasp, m.grip = prof["grasp"], SimpleNamespace(torque_may_be_on=True)
    m.arm = SimpleNamespace(ranges={j: prof["validated_ranges_raw"][j] for j in gt.ARM})
    m.io = SimpleNamespace(read=lambda: dict(zip(gt.ARM, points[0])))
    m.cfg.update(max_points=10 ** 6, max_duration_s=10 ** 6)   # speed and acceleration only: the website splits
    try:                                                      # the sweep into parts where the arm stands still
        m.validate_traj(dict(dt=DT, points=[dict(q=dict(zip(gt.ARM, map(float, p)))) for p in points]))
        return "ok"
    except ValueError as exc:
        return str(exc)[:120]


def main():
    v, a, cap, lagf, sagf, dx, dy = map(float, sys.argv[1:8])
    t0 = time.time()
    prof = json.loads((gt.WS / "configs/motion.json").read_text())["streaming"]
    over = prof.get("track_limit_overrides_raw", {})
    stop = np.array([over.get(j, prof["track_base_raw"]) + prof["track_per_speed_s"] * v for j in gt.ARM])

    hand = list(hp.ALL_HAND_SLOTS)
    tiles = post_deal(0, hand=tuple(hand))
    for t in tiles:
        if t["name"] in hand:
            t["xy"] = np.asarray(t["xy"], float) + [dx, dy]
    name = "_".join(sys.argv[1:8])
    sim = cs.ConnectedSim(tiles, out=Path("outputs/connected_sim/hu_speed") / name, video_dt=1e9, tip_physics=True)
    sim._next_frame = 1e9
    cs.set_active(sim)
    m = sim.belief["left"]
    xy = lambda k: np.asarray(hp.slot_xy(k), float)       # noqa: E731
    sag = hs.load_sag()
    ht = m.q(json.loads((gt.WS / gt.POSES_BY_ARM["left"]).read_text())["hover_test"]["raw"])
    plans = hs.plan_chain(m, hs.ORDER, xy, ht, hp.ALL_HAND_SLOTS)
    z = hs.trimmed(m, hs.zigzag(m, plans, xy), sag)       # as the website plans it
    pts, part, T = hs.timed(m, z, v, a)
    check = server_check(pts, v, a)
    pts = np.vstack([pts, np.repeat(pts[-1:], 60, 0)])
    names = [z[i][0].split()[1] for i in part] + ["H01"] * 60
    off = np.array([sag[k] for k in names])
    off = np.stack([np.convolve(np.pad(off[:, i], 25, mode="edge"), np.ones(51) / 51, "valid") for i in range(5)], 1)
    real = real_arm(pts, LAG_S * lagf, SAT * cap) + sagf * off
    err = np.abs(real - sagf * off - pts).max(0)           # tracking error the server sees (sag is steady, not lag)
    ratio = err / stop
    sim.raw["right"].update(dp.get("right") or {})
    sim.raw["left"].update({j: int(round(x)) for j, x in zip(gt.ARM, real[0])})
    sim.raw["left"]["gripper"] = 2047
    sim.apply()
    c = cs.SimArmClient(lambda e: None, "left")
    c.call("enable")
    r = c.call("traj", dt=DT, points=[dict(q=dict(zip(gt.ARM, map(float, p)))) for p in real], label="ladder")
    st = {k: sim.tile_state(sim.tile_index(k))["state"] for k in hand}
    print(json.dumps(dict(v=v, a=a, cap=cap, lag=lagf, sag=sagf, dx=dx, dy=dy, sweep_s=round(T, 1), server=check,
                          track_ratio=round(float(ratio.max()), 2), joint=gt.ARM[int(ratio.argmax())],
                          sim_ok=bool(r.get("ok")), up=sum(s == "up" for s in st.values()),
                          not_up={k: s for k, s in st.items() if s != "up"},
                          disturbed=[d["tile"] for d in sim.disturbed][:4], wall_s=round(time.time() - t0, 1))),
          flush=True)


if __name__ == "__main__":
    main()
