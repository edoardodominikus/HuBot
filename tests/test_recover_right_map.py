import pytest

from scripts.commission_monitor import bounds
from scripts.execution_supervisor import JOINTS
from scripts.recover_right_map import transfer


def fixture():
    old = {
        j: dict(id=i, drive_mode=0, homing_offset=-497, range_min=921, range_max=2346)
        for i, j in enumerate(JOINTS, 1)
    }
    new = {
        j: dict(r, homing_offset=-405, range_min=832, range_max=3017)
        for j, r in old.items()
    }
    mapping = dict(
        joints={j: dict(r, sign=-1, raw_at_zero=2128.4) for j, r in old.items()}
    )
    limits = {j: [971, 2296] for j in JOINTS}
    pre = {
        j: dict(id=r["id"], Phase=12, model_number=777, status="PASS")
        for j, r in old.items()
    }
    return mapping, old, new, limits, pre, {j: r.copy() for j, r in pre.items()}


def test_feetech_subtracts_offset_no_range_scaling():
    args = fixture()
    result = transfer(*args)
    v = result["shoulder_lift"]
    assert v["zero"] == pytest.approx(2036.4)
    assert v["delta"] == -92 and v["sign"] == -1
    assert v["overlap"] == [971, 2204]
    assert (1590 - v["zero"]) == pytest.approx(1682 - 2128.4)
    motors = {
        j: dict(Homing_Offset=-405, Min_Position_Limit=832, Max_Position_Limit=3017)
        for j in JOINTS
    }
    overlap = bounds(
        dict(limits=args[3], motors=motors, calibration_sha256="a"),
        dict(joints=result, calibration_sha256="a"),
    )
    assert overlap["shoulder_lift"] == (1001, 2174)


@pytest.mark.parametrize(
    "group,key", [(5, "Phase"), (2, "drive_mode"), (2, "id"), (1, "range_max")]
)
def test_bad_identity_or_changed_motor_convention(group, key):
    args = fixture()
    args[group]["elbow_flex"][key] += 1
    with pytest.raises(ValueError):
        transfer(*args)


def test_active_narrowed_limits_are_not_shifted_twice():
    from scripts.check_arm_start import compare

    recovery = transfer(*fixture())
    ranges = {j: info["overlap"] for j, info in recovery.items()}
    motors = {
        j: dict(
            Homing_Offset=-405,
            Min_Position_Limit=832,
            Max_Position_Limit=3017,
            Present_Position=1500,
            Torque_Enable=0,
            Status=0,
            Operating_Mode=0,
            Present_Temperature=34,
            matches_calibration=True,
        )
        for j in JOINTS
    }
    a = dict(calibration_sha256="test", limits=ranges, motors=motors)
    assert bounds(a, dict(calibration_sha256="test", joints=recovery))[
        "elbow_flex"
    ] == (1001, 2174)
    profile = dict(
        approved=True,
        joint_tests_passed=True,
        validated_ranges_raw=ranges,
        multi_joint=dict(approved=True, max_speed_raw_per_s=20),
        streaming=dict(approved=True, max_speed_raw_per_s=20),
        grasp=dict(approved=False),
    )
    assert compare(motors, profile)
    assert not compare(motors, profile, passive=True)
    profile["streaming"]["fast"] = dict(approved=True)
    assert compare(motors, profile, passive=True)
    profile["streaming"]["fast"]["approved"] = False
    motors["elbow_flex"]["Present_Position"] = 2190
    assert compare(motors, profile, passive=True)
