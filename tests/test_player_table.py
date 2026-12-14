from random import Random

import pytest

pytest.importorskip("engine")
from engine.actions import ActionType
from engine.game import Phase, acting_players, get_legal_actions
from engine.match import start_hand

from xlerobot_mahjong.player_table import PlayerTable, TableError, face, robot_rack


def seated():
    room = PlayerTable()
    for name in ("Ada", "Bo", "Cy"):
        room.join(name, name)
    return room


def confirm_robot(room):
    if not room.robot_waiting():
        return False
    g = room.game
    target = g.rob_kong if g.phase == Phase.ROB_KONG else g.last_discard
    room.play_observation(
        list(map(face, robot_rack(g))), face(target[1]) if target else None
    )
    return True


def test_seats_actions_and_private_draws(monkeypatch):
    room = seated()
    monkeypatch.setattr("secrets.randbits", lambda _: 24)
    room.command("Ada", room.revision, "deal")
    g = room.game
    assert room.view("")["hand"] == []
    assert room.view("Bo")["hand"] == list(map(face, g.hands[2]))
    assert not room.view("Cy")["actions"]
    with pytest.raises(TableError):
        room.command("Bo", room.revision, "action", g.hands[0][0])
    with pytest.raises(TableError):
        room.join("fourth", "Fourth")
    while room.pending_draw is None:
        if not confirm_robot(room):
            seat = acting_players(room.game)[0]
            key = next(k for k, v in room.players.items() if v == seat)
            options = room.view(key)["actions"]
            chosen = next((a for a in options if a["kind"] == "PASS"), options[0])
            room.command(key, room.revision, "action", chosen["id"])
    key = next(k for k, v in room.players.items() if v == room.pending_draw)
    before = room.view(key)
    assert before["can_draw"] and not before["actions"] and before["drawn"] is None
    assert before["events"][-1]["tile"] is None
    room.command(key, before["revision"], "draw")
    after = room.view(key)
    assert len(after["hand"]) == len(before["hand"]) + 1
    assert after["drawn"] == face(room.game.last_draw)
    assert room.view("")["events"][-1]["tile"] is None
    with pytest.raises(TableError):
        room.command(key, before["revision"], "draw")
    assert room.revision == after["revision"]


@pytest.mark.parametrize("seed", [24, 274])
def test_four_seats_finish_and_next_deal_carries_match(seed):
    room = seated()
    room.game = start_hand(room.match, seed)
    rng = Random(seed)
    for _ in range(500):
        if room.game.phase == Phase.ENDED:
            break
        if confirm_robot(room):
            continue
        seat = acting_players(room.game)[0]
        key = next(k for k, v in room.players.items() if v == seat)
        view = room.view(key)
        if view["can_draw"]:
            room.command(key, room.revision, "draw")
            continue
        options = view["actions"]
        call = next((a for a in options if a["kind"] == "HU"), None)
        if call is None:
            calls = [a for a in options if a["kind"] not in ("DISCARD", "PASS", "TING")]
            call = rng.choice(calls or options)
        room.command(key, room.revision, "action", call["id"])
    assert room.game.phase == Phase.ENDED and room.match.hands_played == 1
    assert sum(room.view("Cy")["result"]["payments"]) == 0
    scores = room.game.scores
    room.command("Ada", room.revision, "deal")
    assert room.game.scores == scores and room.game.phase == Phase.DISCARD


def test_competing_responses_and_reconnection():
    room = seated()
    for seed in range(80):
        room.game = start_hand(room.match, seed)
        for action in get_legal_actions(room.game, 0):
            if action.type != ActionType.DISCARD:
                continue
            from engine.game import apply_action

            pending, _ = apply_action(room.game, 0, action)
            if len(acting_players(pending)) >= 2:
                break
        else:
            continue
        break
    room.game = pending
    actors = acting_players(pending)
    assert len(actors) >= 2
    a, b = (
        next(k for k, v in room.players.items() if v == seat) for seat in actors[:2]
    )
    version = room.revision
    room.command(a, version, "action", 73)
    room.join(a, "Reconnected")
    assert not room.view(a)["actions"] and room.view(b)["actions"]
    with pytest.raises(TableError):
        room.command(b, version, "action", 73)
    room.command(b, room.revision, "action", 73)
    assert not room.view(b)["can_draw"] or not room.view(b)["actions"]


@pytest.mark.parametrize("profile", ["raised", "fixed", "symmetric", "symmetric105"])
def test_hubot_is_one_seat_and_both_arms_follow_its_moves(monkeypatch, profile):
    import numpy as np

    from demos.player_cameras import PlayerCameras
    from scripts.play_table import GameServer

    room = seated()
    assert [s["id"] for s in room.view("")["seats"] if s["robot"]] == [0]
    assert all(room.view(name)["me"] != 0 for name in room.players)
    monkeypatch.setattr("secrets.randbits", lambda _: 24)
    room.command("Ada", room.revision, "deal")
    # Exercise the same event scheduling as HTTP without opening a socket.
    server = GameServer.__new__(GameServer)
    server.table = room
    server.cameras = True
    server.last_scan_game = None
    server.alternate_reader = False
    server.motion = None
    server.schedule_motion(None)
    camera = PlayerCameras(profile=profile)
    try:

        def joint_positions():
            return {
                side: arm.get_joint_positions().copy()
                for side, arm in camera.arms.items()
            }

        monkeypatch.setattr(camera, "images", joint_positions)
        assert server.motion is None and server.pending_motion
        assert not room.bot_move()
        server.start_robot("Ada", room.revision)
        with pytest.raises(TableError):
            server.start_robot("Ada", room.revision)
        opening = [
            (label, pos)
            for label, pos in camera.movements(*server.motion)
            if isinstance(label, str)
        ]
        assert any("black ball hang flip" in label for label, _ in opening)
        assert any("standing tile to rack · hold" in label for label, _ in opening)
        assert not any("Helper" in label for label, _ in opening)
        for _, positions in opening:
            for side, q in positions.items():
                camera.arms[side].validate(q)
                camera.models[side].raw(q[:5], margin=0)
        for side, prefix in (("right", "Right arm"), ("left", "Left arm")):
            positions = [
                values[side] for label, values in opening if label.startswith(prefix)
            ]
            assert np.ptp(positions, axis=0).max() > 0.25
            np.testing.assert_allclose(positions[-1], camera.parks[side])
        handoff = [v["left"] for label, v in opening if label.startswith("Right arm")]
        assert np.ptp(handoff, axis=0).max() == 0
        assert all(
            not np.allclose(pos["left"], camera.parks["left"])
            for label, pos in opening
            if "flip station" in label
        )
        before = room.game
        with pytest.raises(TableError, match="scan disagrees"):
            room.play_observation([], None)
        assert room.game is before
        room.play_observation(list(map(face, robot_rack(before))), None)
        server.schedule_motion(before)
        discard = face(room.game.discards[0][-1])
        # This body is the actual discard throughout the transition.
        address = camera.addresses[
            camera.arrange(room.game)["discard", 0, len(room.game.discards[0]) - 1]
        ]
        monkeypatch.setattr(camera, "remember_rivers", lambda: None)

        def pose_sample():
            return {
                **joint_positions(),
                "quat": camera.scene.data.qpos[address + 3 : address + 7].copy(),
            }

        monkeypatch.setattr(camera, "images", pose_sample)
        from xlerobot_mahjong.table_slots import TileMove, racks

        motion = []
        for label, pos in camera.movements(*server.motion):
            if isinstance(label, TileMove):
                server.placed(label)
            elif isinstance(label, str):
                motion.append((label, pos))
            elif profile == "symmetric":
                pytest.fail(f"Seed 24 required intervention: {label}")
        if profile == "symmetric":
            assert max(camera.last_slide["slot_errors_mm"]) <= 4
            assert camera.last_slide["max_other_tile_displacement_mm"] <= 2
            assert tuple(server.physical["racks"][0]) == racks(room.game)[0]
            assert sorted(robot_rack(room.game)) == sorted(room.game.hands[0])
            assert racks(room.game)[0][16] is None
        quats = np.array([v["quat"] for _, v in motion])
        turns = np.degrees(
            2 * np.arccos(np.clip(abs((quats[:-1] * quats[1:]).sum(axis=1)), 0, 1))
        )
        # A falling tile accelerates and settles. Check the actual net turn
        # and continuity instead of prescribing ten equal keyframes.
        net = np.degrees(2 * np.arccos(np.clip(abs(quats[0] @ quats[-1]), 0, 1)))
        assert 85 < net < 95
        assert turns.max() < 30
        assert any("Fill rack slot" in label for label, _ in motion)
        assert any(label == "Left arm · discard " + discard for label, _ in motion)
        assert all(
            np.allclose(pos["right"], camera.parks["right"]) for _, pos in motion
        )
        assert all(
            room.view(name)["events"][-1]["kind"] != "DEAL" for name in room.players
        )
    finally:
        camera.scene.close()


def test_open_human_seat_waits_for_replacement():
    room = PlayerTable()
    room.join("Ada", "Ada")
    with pytest.raises(TableError, match="Three people"):
        room.command("Ada", room.revision, "deal")
    assert room.view("Ada")["can_practice"]
    room.join("Bo", "Bo")
    room.join("Cy", "Cy")
    room.command("Ada", room.revision, "deal")
    assert not room.practice
    confirm_robot(room)
    seat = acting_players(room.game)[0]
    key = next(k for k, v in room.players.items() if v == seat)
    room.command(key, room.revision, "leave")
    assert room.view("")["can_join"]
    assert not room.bot_move()
    room.join("Dan", "Dan")
    assert room.players["Dan"] == seat
    assert room.view("Dan")["can_draw"] or room.view("Dan")["actions"]


def test_smaller_group_can_choose_practice():
    room = PlayerTable()
    room.join("Ada", "Ada")
    room.command("Ada", room.revision, "practice")
    assert room.practice and room.view("Ada")["seats"][2]["name"] == "Computer 2"


def test_public_groups_robot_rack_and_rejected_claim():
    from collections import Counter

    from engine.game import apply_action
    from engine.hand import Meld, MeldType

    room = seated()
    for seed in range(100):
        game = start_hand(room.match, seed)
        game.turn = 1
        for action in get_legal_actions(game, 1):
            if action.type == ActionType.DISCARD:
                pending, _ = apply_action(game, 1, action)
                if pending.phase == Phase.RESPONSE and 0 in acting_players(pending):
                    break
        else:
            continue
        break
    room.game = pending
    with pytest.raises(TableError, match="offered tile"):
        room.play_observation(list(map(face, pending.hands[0])), None)
    assert room.game is pending
    pending.melds[2] = [Meld(MeldType.PON, (5, 5, 5), 5, 1)]
    view = room.view("Ada")
    assert Counter(view["robot_hand"]) == Counter(map(face, pending.hands[0]))
    assert view["seats"][2]["melds"] == [{"kind": "PON", "tiles": ["6m"] * 3}]
    assert view["seats"][2]["rack_triplets"] == []
    assert view["seats"][0]["status"] == "Respond to claim"
    assert not room.bot_move()


def test_scan_rejects_missing_shared_and_ambiguous_boxes():
    from demos.player_scan import read_slots
    from xlerobot_mahjong.yolo import Detection

    detections = [
        Detection("1p", 0.99, [0, 0, 10, 10]),
        Detection("2p", 0.96, [7, 0, 15, 10]),
    ]
    assert read_slots(detections, [(4, 5), (5, 5), (8, 5), (14, 5), (20, 5)]) == [
        "1p",
        None,
        None,
        "2p",
        None,
    ]


@pytest.mark.parametrize(
    "kind,tiles,offered",
    [
        ("CHI", (0, 1, 2), 1),
        ("PON", (5, 5, 5), 5),
        ("MING_KONG", (8, 8, 8, 8), 8),
        ("AN_KONG", (4, 4, 4, 4), None),
        ("ADD_KONG", (6, 6, 6, 6), None),
    ],
)
def test_physical_meld_sources_and_order(kind, tiles, offered):
    from engine.hand import Meld, MeldType

    from xlerobot_mahjong.table_slots import racks, track_transition

    g = start_hand(seated().match, 24)
    seat = 2
    counts = list(tiles)
    if offered is not None:
        counts.remove(offered)
        g.discards[1] = [offered, offered]
    if kind == "ADD_KONG":
        counts = counts[-1:]
        g.melds[seat] = [Meld(MeldType.PON, tiles[:3], tiles[0], 1)]
    hand = [27] * 16
    positions = [1, 5, 10, 14][: len(counts)]
    for i, t in zip(positions, counts):
        hand[i] = t
    g.hands[seat] = hand
    after = g.clone()
    after.hands[seat] = [t for i, t in enumerate(hand) if i not in positions]
    after.melds[seat] = [Meld(MeldType(kind), tiles)]
    event = dict(
        type=kind if kind in ("CHI", "PON") else "KONG",
        player=seat,
        tile=tiles[0] if offered is None else offered,
        kind=kind,
    )
    if offered is not None:
        event["from"] = 1
        after.discards[1].pop()
    if kind == "CHI":
        event["tiles"] = tiles
    track_transition(g, after, [event])
    moves = after.tile_moves
    assert [m.face for m in moves] == (
        list(tiles) if kind != "ADD_KONG" else [tiles[-1]]
    )
    assert {m.source[2] for m in moves if m.source[0] == "hand"} == set(positions)
    assert all(racks(after)[seat][i] is None for i in positions)
    assert all(
        racks(after)[seat][i] == hand[i] for i in range(16) if i not in positions
    )
    assert [m.source for m in moves if m.source[0] == "discard"] == (
        [("discard", 1, 1)] if offered is not None else []
    )
    assert len({m.target for m in moves}) == len(moves)


def test_announced_upgrade_waits_for_rob_window():
    from engine.hand import Meld, MeldType

    from xlerobot_mahjong.table_slots import track_transition

    g = start_hand(seated().match, 24)
    g.hands[2] = [6, 8]
    g.melds[2] = [Meld(MeldType.PON, (6, 6, 6), 6, 1)]
    pending = g.clone()
    pending.phase = Phase.ROB_KONG
    pending.rob_kong = (2, 6)
    track_transition(
        g,
        pending,
        [dict(type="KONG", kind="ADD_KONG", player=2, tile=6, announced=True)],
    )
    assert not pending.tile_moves
    final = pending.clone()
    final.rob_kong = None
    final.hands[2] = [8]
    final.melds[2] = [Meld(MeldType.ADD_KONG, (6, 6, 6, 6), 6, 1)]
    track_transition(pending, final, [])
    assert len(final.tile_moves) == 1 and final.tile_moves[0].target == (
        "group",
        2,
        0,
        3,
    )


def test_wall_sensor_tracks_shifted_stack_and_physical_layer_changes():
    import numpy as np

    from demos.lack_replay_layout import PLAYER_BUFFER
    from demos.player_cameras import PlayerCameras
    from xlerobot_mahjong.table_slots import wall_source

    camera = PlayerCameras()
    try:
        game = start_hand(seated().match, 24)
        ids = camera.arrange(game)
        upper = ids["hand", 0, 16]
        bottom_pose = camera.wall_pose(0, 1)
        lower = next(
            i
            for i in range(len(camera.addresses))
            if np.allclose(camera.scene.tile_pose(i)[:3], bottom_pose[:3])
        )
        # The engine knows only the calibrated stack, the camera must find the shift.
        shift = np.array([0.004, 0, 0])
        for i, layers in [(lower, 1), (upper, 2)]:
            p = camera.wall_pose(0, layers)
            p[:3] += shift
            camera.scene.set_tile_pose(i, p)
        for head, tile in ((0, upper), (1, lower)):
            _, stack, layers = wall_source(head, 75, True)
            observed = camera.observe_stack(stack, layers)
            np.testing.assert_allclose(
                observed[:3], camera.scene.tile_pose(tile)[:3], atol=0.0015
            )
            list(
                camera.carry(
                    "right",
                    tile,
                    observed,
                    camera.layout.flat_pose(0, PLAYER_BUFFER, face_down=True),
                )
            )
            assert camera.last_grasp["hold_bilateral_steps"] == 200
            assert camera.last_grasp["min_hold_lift_mm"] >= 25
            camera.observe_stack(stack, layers - 1)
            # Clear the buffer before the next right arm transfer.
            if head == 0:
                camera.scene.set_tile_pose(tile, camera.layout.racks[0][16])
        assert wall_source(2, 75, True) == ("stock", 1, 2)
        camera.observe_stack(1, 2)
        with pytest.raises(ValueError):
            camera.observe_stack(0, 1)
    finally:
        camera.scene.close()


def test_opening_flower_and_replacement_use_opposite_wall_ends():
    from engine.tiles import is_flower
    from engine.wall import shuffled_wall

    from xlerobot_mahjong.table_slots import dealer_draws, racks, wall_interval

    seed = next(s for s in range(200) if is_flower(shuffled_wall(Random(s))[64]))
    g = start_hand(seated().match, seed)
    moves = dealer_draws(g)
    assert moves[0].face == shuffled_wall(Random(seed))[64]
    assert moves[0].kind == "FLOWER" and moves[0].source == ("stock", 0, 2)
    assert moves[-1].kind == "DEAL" and moves[-1].source[1] > 0
    assert moves[-1].face == racks(g)[g.dealer][16]
    assert wall_interval(g) == (1, 1 + len(g.wall))


def test_rack_visibility_uses_depth_from_each_camera():
    import numpy as np

    from demos.player_cameras import PlayerCameras
    from xlerobot_mahjong.perception import CameraCalibration

    cal = CameraCalibration(np.eye(3), np.eye(4))
    depth = np.ones((24, 24))
    depth[4:7, 4:7] = 0.85
    depth[15:18, 15:18] = 1.1
    assert PlayerCameras.slot_visibility(
        cal, depth, [(5, 5, 1), (10, 10, 1), (16, 16, 1), (30, 30, 1)]
    ) == ["occluded", "surface visible", "behind slot", "outside frame"]


def test_multiplayer_rack_uses_one_rgbd_frame_and_rejects_partial_obstruction(
    monkeypatch,
):
    import numpy as np

    from demos.player_cameras import PLAYER_CAMERA, PlayerCameras
    from xlerobot_mahjong.table_slots import dealer_draws

    camera = PlayerCameras()
    try:
        game = start_hand(seated().match, 24)
        dealer_draws(game)
        camera.arrange(game)
        frames = []
        render = camera.scene.rgbd

        def capture(name, w, h):
            frames.append(name)
            return render(name, w, h)

        monkeypatch.setattr(camera.scene, "rgbd", capture)
        images = camera.scan_views(game, alternate=True)
        assert frames == [PLAYER_CAMERA]
        assert images["hubot_pov"][0].shape == (720, 1280, 3)
        assert len(images["rack_reader"][1]) == 17
        assert (
            camera.sensor_views["rack_reader"]["visibility"] == ["surface visible"] * 17
        )
        # Cover part of the last face with a tile closer to the lens.
        blocker = camera.layout.racks[0][-1].copy()
        blocker[:3] += [-0.020, -0.016, 0.030]
        camera.scene.set_tile_pose(0, blocker)
        camera.scan_views(game)
        assert camera.sensor_views["rack_reader"]["visibility"][-1] == "occluded"
        assert np.allclose(camera.scene.tile_pose(0), blocker)
    finally:
        camera.scene.close()


def test_missed_pickup_does_not_move_the_table(monkeypatch):
    import numpy as np

    from demos import player_contact
    from demos.player_cameras import PLAYER_BUFFER, PlayerCameras
    from xlerobot_mahjong.table_slots import dealer_draws

    camera = PlayerCameras()
    try:
        game = start_hand(seated().match, 24)
        (move,) = dealer_draws(game)
        tile = camera.arrange(game)[move.target]
        source = camera.wall_pose(0, 2)
        camera.scene.set_tile_pose(tile, source)
        initial = camera.scene.data.qpos.copy()

        def miss(scene, *args, **kwargs):
            scene.data.qpos[:] = 0
            return {"success": False, "status": "not_held"}

        monkeypatch.setattr(player_contact, "lift_with_contact", miss)
        target = camera.layout.flat_pose(0, PLAYER_BUFFER, face_down=True)
        with pytest.raises(ValueError, match="not_held"):
            list(camera.carry("right", tile, source, target))
        np.testing.assert_array_equal(initial, camera.scene.data.qpos)
    finally:
        camera.scene.close()


def test_deal_preview_does_not_wait_for_gpu(monkeypatch):
    import subprocess
    import threading
    from types import SimpleNamespace

    import numpy as np

    from scripts.play_table import GameServer

    room = seated()
    monkeypatch.setattr("secrets.randbits", lambda _: 24)
    room.command("Ada", room.revision, "deal")
    server = GameServer.__new__(GameServer)
    server.lock = threading.Lock()
    server.table = room
    server.alternate_reader = False
    server.last_scan_game = None
    server.motion = None
    server.schedule_motion(None)
    server.start_robot("Ada", room.revision)
    motion = server.motion

    def no_queue(*args, **kwargs):
        pytest.fail("Deal preview must not submit or wait for GPU work")

    monkeypatch.setattr(subprocess, "check_output", no_queue)
    renderer = SimpleNamespace(
        scan_views=lambda *a, **kw: {
            "rack_reader": (np.zeros((20, 20, 3), np.uint8), [])
        },
        sensor_views={"rack_reader": {"camera": "upright_player", "visibility": []}},
    )
    server.scan(renderer, room.game, preview=True)
    assert server.motion is motion
    assert server.scan_game is room.game
    assert server.scan_images["rack_reader"].startswith(b"\xff\xd8")
    assert server.sensor_reports["rack_reader"]["preview"]
    assert not server.scan_labels


def test_fixed_camera_clears_rack_and_work_area_without_moving_lens():
    import numpy as np

    from demos.player_cameras import PlayerCameras
    from scripts.search_player_park import (
        blocked_targets,
        calibration,
        geometry,
        opening,
    )

    baseline = PlayerCameras(profile="measured")
    try:
        opening(baseline)
        lens = calibration(baseline).world_from_camera.copy()
        assert geometry(baseline)[0][-1] < 81
    finally:
        baseline.scene.close()

    camera = PlayerCameras(profile="fixed")
    try:
        game = opening(camera)
        np.testing.assert_allclose(calibration(camera).world_from_camera, lens)
        assert geometry(camera) == ([81] * 17, {})
        assert not list(blocked_targets(camera))
        camera.scan_views(game)
        assert (
            camera.sensor_views["rack_reader"]["visibility"] == ["surface visible"] * 17
        )
    finally:
        camera.scene.close()


def test_symmetric_opening_uses_saved_lens_and_clear_tile_surfaces():
    import json

    import numpy as np

    from scripts.audit_symmetric import report
    from scripts.d435i_table_pose import TABLE_TO_MARKER
    from scripts.search_player_park import ROOT, PlayerCameras, calibration, opening

    c = PlayerCameras()
    try:
        game = opening(c)
        np.testing.assert_allclose(c.scene.config["table_size"][:2], [0.55, 0.55])
        np.testing.assert_allclose([p[0] for p in c.stacks[31:]], 0.225)
        for seat in (1, 3):
            np.testing.assert_allclose(
                sorted(p[0] for p in c.layout.racks[seat]),
                np.linspace(-0.1075, 0.2605, 17),
            )
        for side, sign in [("left", 1), ("right", -1)]:
            np.testing.assert_allclose(
                c.scene.data.body(side + "_base").xpos,
                [-0.252635, sign * 0.185, 0.0024],
            )
        cfg = json.loads((ROOT / "configs/stand_setup.json").read_text())
        pose = json.loads((ROOT / cfg["table_calibration"]).read_text())
        camera = calibration(c).world_from_camera
        np.testing.assert_allclose(
            camera[:3, 3], TABLE_TO_MARKER.T @ pose["camera_position_in_marker_m"]
        )
        np.testing.assert_allclose(
            camera[:3, :3].T,
            pose["marker_to_camera_rotation"] @ TABLE_TO_MARKER,
            atol=1e-7,
        )
        audit = report(c, game)
        assert len(audit["samples"]) == 108
        assert set(audit["samples"].values()) == {81}
        assert not audit["work_points_blocked"]
        c.scan_views(game)
        assert c.sensor_views["rack_reader"]["visibility"] == ["surface visible"] * 17
    finally:
        c.scene.close()
