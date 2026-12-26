import json, sys, predict
S = [("0 today (no operator waits)", "grasp_tile.orig.py", {}),
     ("A code only", "grasp_tile.new.py", {}),
     ("A + B1 descend 30", "grasp_tile.new.py", {"grasp": {"descend_speed_raw_per_s": 30}}),
     ("A + B1 + B2 gripper 150", "grasp_tile.new.py", {"grasp": {"descend_speed_raw_per_s": 30, "gripper_speed_raw": 150}}),
     ("A + B1..B3 max_move 800", "grasp_tile.new.py", {"grasp": {"descend_speed_raw_per_s": 30, "gripper_speed_raw": 150}, "multi_joint": {"max_move_raw": 800}}),
     ("A + B1..B4 speed 120 / servo 180 / accel 2", "grasp_tile.new.py", {"grasp": {"descend_speed_raw_per_s": 30, "gripper_speed_raw": 150}, "acceleration_raw": 2, "multi_joint": {"max_move_raw": 800, "max_speed_raw_per_s": 120, "servo_speed_raw": 180}}),
     ("orig code + B1..B4", "grasp_tile.orig.py", {"grasp": {"descend_speed_raw_per_s": 30, "gripper_speed_raw": 150}, "acceleration_raw": 2, "multi_joint": {"max_move_raw": 800, "max_speed_raw_per_s": 120, "servo_speed_raw": 180}})]
out = []
for name, code, over in S:
    t, ph, j = predict.run(code, over, verbose="-v" in sys.argv)
    lag = max(float(s.split("lag ")[1]) for d, s in ph if "lag" in s)
    mv = sum(d for d, s in ph if s.startswith("move")); gr = sum(d for d, s in ph if s.startswith("gripper"))
    print(f"{name:45s} {t:6.1f} s  moves {mv:5.1f}  gripper alone {gr:4.1f}  worst lag/limit {lag:.2f}", flush=True)
    out.append(dict(stage=name, code=code, override=over, seconds=round(t, 1), worst_lag_ratio=lag))
json.dump(out, open("stages.json", "w"), indent=1)
