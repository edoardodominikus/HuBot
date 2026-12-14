"""Optional simulated placement from B. The space to the right must be empty."""

from demos.lack_wall_turn import place_held
from demos.left_arm_round import jaw_frame


def check_lane(x, y, lead, others):
    """Conservative center check for a flat row, before contact replay."""
    for i, pose in others:
        u, v, h = pose[:3]
        if h > 0 and abs(x - u) < 0.024 and y - lead - 0.090 < v < y + 0.022:
            raise ValueError(
                f"Tile {i} blocks the destination or right side of the slide"
            )


def slide(scene, arm, tile, park, settings, monitor, *, tile_rotation, park_after=True):
    if arm.side != "left" or not park_after:
        raise ValueError("Only for a simulated left arm placement returning to park")
    x, y, z = settings["center_m"]
    # Release further right for targets close to the shoulder. All lengths in m.
    lead = max(0.013, y - 0.086) if x < -0.14 else 0.013
    check_lane(
        x,
        y,
        lead,
        ((i, scene.tile_pose(i)) for i in range(scene.config["count"]) if i != tile),
    )
    staging = dict(settings, center_m=[x, y - lead, z], opening_rad=0.30)
    place_held(
        scene,
        arm,
        tile,
        park,
        staging,
        monitor,
        tile_rotation=tile_rotation,
        park_after=False,
    )
    delta = scene.tile_pose(tile)[:3] - [x, y, 0.0072]
    if (
        abs(delta[0]) > 0.004
        or abs(delta[2]) > 0.002
        or not -lead - 0.011 < delta[1] < -lead + 0.004
    ):
        raise ValueError(f"Outside slide corridor {delta * 1000}")
    q = scene.data.ctrl[arm.aids].copy()
    rot = jaw_frame([1, 0], 0, -90)
    # The outside of the fixed jaw pushes the right edge. Back away before lifting.
    # Distances below are site offsets in mm, specific to the simulated ball pads.
    start = -48 - 1000 * lead
    for name, dy, h, dt in [
        ("above tile", start, 44, 0.6),
        ("behind tile", start, 11, 0.65),
        ("align", -39.4, 11, 0.9 + 30 * (lead - 0.013)),
        ("withdraw", -46, 11, 0.35),
        ("lift clear", -46, 50, 0.6),
    ]:
        q = arm.inverse([x, y + dy * 0.001, h * 0.001], rot, seed=q, tolerance=0.005)
        q[-1] = 0.03
        monitor.move(name, q, dt)
    monitor.move("park", park, 1.3)
    monitor.settle(0.3)
