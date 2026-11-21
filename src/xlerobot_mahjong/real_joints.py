"""Map calibrated SO-101 raw encoder counts to MuJoCo joint radians and back.

For the five arm joints the map is affine, one sign and one zero per joint:

    sim_rad = sign * (raw - raw_at_zero) * 2*pi / 4096

The gripper uses the same form, with raw_at_zero being the closed jaw reading.
The parameters come from ``scripts/fit_real_joint_map.py`` and live in
``configs/real_joint_map.yaml``. Raw targets outside the LeRobot calibration
range are refused instead of clipped.
"""

from pathlib import Path

import numpy as np
import yaml

from .robot import JOINTS

COUNTS_PER_RAD = 4096 / (2 * np.pi)
DEFAULT_MAP = Path(__file__).resolve().parents[2] / "configs/real_joint_map.yaml"


class RealJointMap:
    def __init__(self, path=DEFAULT_MAP):
        cfg = yaml.safe_load(Path(path).read_text())
        joints = cfg["joints"]
        self.sign = np.array([joints[n]["sign"] for n in JOINTS], float)
        self.zero = np.array([joints[n]["raw_at_zero"] for n in JOINTS], float)
        self.raw_min = np.array([joints[n]["range_min"] for n in JOINTS], float)
        self.raw_max = np.array([joints[n]["range_max"] for n in JOINTS], float)
        self.base_position_m = np.array(cfg["base_position_m"], float)

    def raw_to_sim(self, raw):
        raw = np.asarray([raw[n] for n in JOINTS] if isinstance(raw, dict) else raw, float)
        return self.sign * (raw - self.zero) / COUNTS_PER_RAD

    def sim_to_raw(self, q, *, margin=20):
        """Return integer raw targets, or raise if any falls outside the calibrated range."""
        raw = np.rint(self.zero + self.sign * np.asarray(q, float) * COUNTS_PER_RAD)
        # The gripper's calibrated end is its closed stop, so it gets no margin.
        # Grip force must come from a torque limit, never a target beyond that stop.
        pad = np.r_[[margin] * 5, 0]
        low, high = self.raw_min + pad, self.raw_max - pad
        bad = [
            f"{n}: {int(r)} not in [{int(lo)}, {int(hi)}]"
            for n, r, lo, hi in zip(JOINTS, raw, low, high)
            if not lo <= r <= hi
        ]
        if bad:
            raise ValueError("Target outside calibrated range: " + "; ".join(bad))
        return dict(zip(JOINTS, raw.astype(int).tolist()))
