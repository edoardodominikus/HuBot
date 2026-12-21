"""roll_for_yaw works out every wrist roll from one pose since 2026-12-16. It must answer like the old loop."""
import numpy as np
import pytest

from scripts.real_arm_model import RealArmModel


def old_loop(m, q, yaw):
    want, lim, best = np.deg2rad(yaw + 90.0), m.limits()[4], None
    for r in np.linspace(lim[0], lim[1], 721):
        c = m.closing_dir(np.r_[q[:4], r])
        diff = abs(((np.arctan2(c[1], c[0]) - want) + np.pi / 2) % np.pi - np.pi / 2)
        score = diff + 0.05 * abs(r - q[4])
        if best is None or score < best[0]:
            best = (score, r, diff)
    return best[1], float(np.degrees(best[2]))


@pytest.mark.parametrize("arm", ["left", "right"])
def test_same_answer_as_trying_every_roll(arm):
    m, rng = RealArmModel(arm=arm), np.random.default_rng(3)
    lim = m.limits()
    for _ in range(40):
        q, yaw = rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(-180, 180)
        (r0, d0), (r1, d1) = old_loop(m, q, yaw), m.roll_for_yaw(q, yaw)
        assert abs(r0 - r1) < 1e-9 and abs(d0 - d1) < 1e-6
