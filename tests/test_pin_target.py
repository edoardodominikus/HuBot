import numpy as np
import pytest

from scripts.check_arm_start import compare
from scripts.pin_target import back_edges, match_target, pickup_candidate


def test_pin_preserves_target_not_order():
    t = dict(x_mm=25, y_mm=-75, yaw_deg=-89, size_mm=[30, 22])
    other = dict(t, y_mm=-53)
    assert match_target([other, t], [25, -75], 89) == t
    for tiles in ([other], [t, t], [dict(t, yaw_deg=2)], [dict(t, size_mm=[54, 22])]):
        with pytest.raises(ValueError):
            match_target(tiles, [25, -75], 89)


def test_depth_and_geometry_are_not_permission():
    survey = dict(
        calibration="new",
        verified=False,
        arms={"right": dict(nominal_base_from_table=np.eye(4))},
    )
    row = dict(
        pose="new",
        calibration_verified=False,
        geometry_block="Adjacent surface at jaw height",
        geometry=dict(center_mm=[23, -76, 30.8], jaw_axis_deg=-87),
        target_id="x",
    )
    proposal = pickup_candidate(row, survey, "right")
    assert proposal["table_center_mm"] == [23, -76, 23.8]
    assert (
        not proposal["motion_allowed"] and row["geometry_block"] in proposal["blocks"]
    )
    with pytest.raises(ValueError):
        pickup_candidate(dict(row, pose="old"), survey, "right")


def test_clear_face_and_missing_seams():
    patch = np.full((161, 161, 3), 165, np.uint8)
    patch[50:111, 58:103] = [65, 95, 66]
    delta, yaw, _ = back_edges(patch)
    assert np.linalg.norm(delta) <= 2 and abs(yaw) <= 6
    patch[:] = [65, 95, 66]
    with pytest.raises(ValueError):
        back_edges(patch)


def test_preflight_register_pass_is_not_a_motion_range_check():
    row = dict(
        Present_Position=1000,
        Torque_Enable=0,
        Status=0,
        Operating_Mode=0,
        Present_Temperature=35,
        matches_calibration=True,
    )
    motors = {str(k): dict(row) for k in range(5)}
    motors["shoulder_lift"] = dict(row, Present_Position=925)
    profile = dict(
        approved=True,
        joint_tests_passed=True,
        multi_joint=dict(approved=True),
        grasp=dict(approved=True),
        validated_ranges_raw={k: [971, 2296] for k in motors},
    )
    assert compare(motors, profile) == [
        "shoulder_lift 925 outside approved [971, 2296]"
    ]
    motors["shoulder_lift"]["Present_Position"] = 1112
    assert not compare(motors, profile)


def test_finger_sweeps_check_both_axes_and_never_clear_missing_depth():
    from types import SimpleNamespace

    from scripts.pin_target import finger_sweeps

    def points(depth, pixel, radius):
        if pixel[0] < 0:
            return np.empty((0, 3))
        u, v = np.mgrid[-2:3:1, -2:3:1]
        z = 28 if pixel[1] > 0 else 0
        return np.column_stack(
            [u.ravel() + pixel[0], v.ravel() + pixel[1], np.full(u.size, z)]
        )

    check = SimpleNamespace(
        s=SimpleNamespace(project=lambda xyz: np.array(xyz)[:, :2]), points=points
    )
    a, b = finger_sweeps(
        check, None, np.zeros(2), 28, np.array([1, 0]), np.array([0, 1])
    )
    assert [t["status"] for t in a["tips"]] == ["lower surface observed", "obstruction"]
    assert [t["status"] for t in b["tips"]] == ["unknown", "lower surface observed"]
    assert not a["clearance_verified"] and not b["clearance_verified"]


def test_pin_refinement_requires_same_face_and_distinct_samples():
    from scripts.pin_target import same_face

    def sample(u, yaw=0, x=0):
        return dict(
            pin=[u, 10],
            geometry=dict(
                center_mm=[x, 0, 28],
                yaw_deg=yaw,
                face_uv=[[0, 0], [22, 0], [22, 30], [0, 30]],
            ),
        )

    a = sample(10)
    assert same_face([a, a], [9, 12]) is None
    assert same_face([a, sample(13, 24)], [9, 12]) is None
    assert same_face([a, sample(13, 0, 22)], [9, 12]) is None
    assert same_face([a, sample(13)], [1, 12]) is None
    assert same_face([a, sample(13)], [23, 12]) is None
    assert same_face([a, sample(13, 3)], [9, 12]) == a
