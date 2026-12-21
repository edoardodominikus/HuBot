import pytest

from scripts.park_evidence import static_window


def test_static_unqualified():
    lim = {str(k): [100, 200] for k in range(6)}
    audit = dict(
        arm="right",
        blocks=[],
        monotonic_ns=0,
        limits=lim,
        motors={
            k: dict(Torque_Enable=0, Status=0, matches_calibration=True) for k in lim
        },
    )
    rows = [
        dict(
            arm="right", positions=dict.fromkeys(lim, 200), stamp_ns=(i + 1) * 125000000
        )
        for i in range(20)
    ]
    r = static_window(rows, audit)
    assert (
        not r["motion_allowed"]
        and len(r["blocks"]) == 7
        and r["margin_counts"]["0"] == 0
    )
    rows[-1]["stamp_ns"] += 1000000000
    with pytest.raises(ValueError):
        static_window(rows, audit)
