import json, sys, predict, numpy as np
sys.path.insert(0, predict.SB + "/scripts"); import smooth_path
base = {"grasp": {"descend_speed_raw_per_s": 30, "gripper_speed_raw": 150}}
def mm(n): return lambda job, gt: setattr(job, "max_move", n)
for name, over, hook in [("A+B1+B2+B3 (max_move 800)", dict(base, multi_joint={"max_move_raw": 800}), mm(800)),
                         ("A+B1..B4 speed 115 / servo 180 / accel 2", dict(base, acceleration_raw=2, multi_joint={"max_move_raw": 800, "max_speed_raw_per_s": 115, "servo_speed_raw": 180}), mm(800))]:
    t, ph, j = predict.run("grasp_tile.new.py", over, hook=hook)
    print(f"{name:45s} {t:6.1f} s", flush=True)
# B5: transit chains as one traj at streaming 100 counts/s, 100 counts/s^2 (smooth_path, the stand_tile method)
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
rest = [2138, 958, 3140, 1891, 2048]; ht = [1993, 1493, 2589, 2686, 2049]; above = [2054, 1513, 2571, 2760, 2048]
risen = [1681, 1888, 2239, 2760, 2048]
for nm, w in (("rest -> hover_test -> above tile", [rest, ht, above]), ("risen at place -> hover_test -> rest", [risen, ht, rest]), ("risen at place -> rest direct", [risen, rest])):
    for v in (100,):
        pts, seg, T = smooth_path.time_path([np.array(x, float) for x in w], [v] * (len(w) - 1), v, 100, 0.02)
        print(f"traj {nm}: {T:.1f} s (+0.1 s end ticks)")
