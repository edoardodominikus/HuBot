"""The planner and the window draw from the arm model at the same time; IK must stay correct."""
import sys, threading, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from real_arm_model import RealArmModel

POS = {"shoulder_pan": 2668, "shoulder_lift": 2205, "elbow_flex": 1992, "wrist_flex": 2866, "wrist_roll": 3493}


class ThreadTests(unittest.TestCase):
    def test_ik_correct_while_another_thread_uses_the_model(self):
        m = RealArmModel()
        q = m.q(POS)
        tip = m.tip(q)
        stop = threading.Event()
        def hammer():
            other = m.q(dict(POS, shoulder_pan=2200, shoulder_lift=1100))
            while not stop.is_set():
                m.tip(other); m.jaw_tips(other, 2500); m.project(other, [[-0.1, 0, 0.015]])
        t = threading.Thread(target=hammer, daemon=True); t.start()
        try:
            for z in (0.041, 0.026, 0.011, 0.007):
                qq, err, tilt = m.ik(np.array([tip[0], tip[1], z]), q[4], q)
                self.assertLess(err, 0.001, f"z {z}: IK error {err * 1000:.1f} mm")
        finally:
            stop.set(); t.join()


if __name__ == "__main__":
    unittest.main()
