"""Record a randomized four-seat Taiwanese hand and its result in MuJoCo."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import cv2
import mujoco
import numpy as np
from engine import tiles, wall
from engine.actions import ActionType
from engine.game import acting_players, apply_action, get_legal_actions, new_game
from engine.hand import MeldType
from scipy.spatial.transform import Rotation, Slerp

from demos.lack_replay_layout import PICKUP as LACK_PICKUP
from demos.lack_replay_layout import RELEASE as LACK_RELEASE
from demos.lack_replay_layout import LackReplayLayout
from demos.lack_setup import camera_toward
from xlerobot_mahjong.game_state import EventType, GameEvent, GameSnapshot, Phase
from xlerobot_mahjong.layouts import table_config
from xlerobot_mahjong.manipulation import MujocoRobotBackend, TileState
from xlerobot_mahjong.practice_strategy import choose_response, rank_discards
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import Scene

SIZE = (1280, 720)
FPS = 20
PLAYER_CAMERA = "upright_player"
SEATS = ("East", "South", "West", "North")
ARM_MOUNT = [-0.465, -0.380, 0.0]
PICKUP = [-0.295, -0.380, 0.0072]
RELEASE = [-0.245, -0.315, 0.007]
ENGINE_FACES = tuple(
    [f"{r}{s}" for s in "msp" for r in range(1, 10)]
    + ["1z", "2z", "3z", "4z", "7z", "6z", "5z"]
    + [f"{r}f" for r in range(1, 9)]
)


def _public_snapshot(state, phase):
    """Give the strategy its own hand and the visible table only."""
    discards = tuple(
        tuple(
            GameEvent(
                f"river-{seat}-{index}",
                1,
                EventType.DISCARD_CONFIRMED,
                seat,
                ENGINE_FACES[tile],
            )
            for index, tile in enumerate(pile)
        )
        for seat, pile in enumerate(state.discards)
    )
    melds = tuple(
        tuple(
            GameEvent(
                f"meld-{seat}-{index}",
                1,
                {
                    MeldType.CHI: EventType.CHI_CONFIRMED,
                    MeldType.PON: EventType.PONG_CONFIRMED,
                }.get(meld.type, EventType.KONG_CONFIRMED),
                seat,
                meld_tiles=tuple(ENGINE_FACES[tile] for tile in meld.tiles),
            )
            for index, meld in enumerate(pile)
            if seat == 0 or meld.is_exposed
        )
        for seat, pile in enumerate(state.melds)
    )
    source = None
    if phase == Phase.AWAITING_RESPONSE and state.last_discard is not None:
        source_seat, _ = state.last_discard
        if discards[source_seat]:
            source = discards[source_seat][-1]
    return GameSnapshot(
        0,
        tuple(ENGINE_FACES[tile] for tile in state.hands[0]),
        state.turn,
        phase=phase,
        discards=discards,
        last_discard=source,
        melds=melds,
    )


def _robot_action(state, choices):
    discards = {
        ENGINE_FACES[action.tile]: action
        for action in choices
        if action.type == ActionType.DISCARD
    }
    if discards:
        score = rank_discards(
            _public_snapshot(state, Phase.AWAITING_DISCARD), list(discards)
        )[0]
        return discards[score["tile"]]

    passing = next(action for action in choices if action.type == ActionType.PASS)
    snapshot = _public_snapshot(state, Phase.AWAITING_RESPONSE)
    if snapshot.last_discard is None:
        return passing
    _, face = state.last_discard
    chi_offsets = {
        ActionType.CHI_LOW: (-2, -1),
        ActionType.CHI_MID: (-1, 1),
        ActionType.CHI_HIGH: (1, 2),
    }
    meld_actions = {}
    for action in choices:
        if action.type in chi_offsets:
            numbers = sorted(
                [face, *(face + offset for offset in chi_offsets[action.type])]
            )
        elif action.type in (ActionType.PON, ActionType.KONG):
            numbers = [face] * (3 if action.type == ActionType.PON else 4)
        else:
            continue
        meld_actions[tuple(ENGINE_FACES[number] for number in numbers)] = action
    if not meld_actions:
        return passing
    decision = choose_response(
        snapshot,
        allowed_melds=meld_actions.keys(),
        replacement_can_hu=False,
        allow_hu=False,
    )
    return meld_actions.get(decision.meld_tiles, passing)


def game_steps(seed, *, robot_strategy=False):
    """Play one shuffled hand. Optionally give seat 0 the shared strategy."""
    state = new_game(seed, game_id=f"simulation-{seed}")
    yield state, state.events
    rng = Random(seed)
    while players := acting_players(state):
        seat = players[0]
        choices = get_legal_actions(state, seat)
        win = next((action for action in choices if action.type == ActionType.HU), None)
        action = win or (
            _robot_action(state, choices)
            if robot_strategy and seat == 0
            else rng.choice(choices)
        )
        state, events = apply_action(state, seat, action)
        yield state, events


def seat_pose(seat, x, y, z, tilt=0):
    rotation = Rotation.from_euler("z", seat * np.pi / 2)
    position = rotation.apply([x, y, z])
    if tilt:
        rotation *= Rotation.from_euler("x", tilt)
    return np.r_[position, np.roll(rotation.as_quat(), 1)]


def player_slots(hands, discards, melds, flowers, height, winner=None):
    """Return one face and target pose for each occupied player slot."""
    slots = {}
    for seat in range(4):
        reveal = seat == winner
        for index, face in enumerate(hands[seat]):
            slots["hand", seat, index] = (
                face,
                seat_pose(
                    seat,
                    (index - 7.5) * 0.023,
                    -0.350,
                    height / 2 + 0.0002 if reveal else 0.0152,
                    tilt=0 if reveal else np.pi / 2,
                ),
            )
        for index, face in enumerate(discards[seat]):
            slots["discard", seat, index] = (
                face,
                seat_pose(
                    seat,
                    (index % 5 - 2) * 0.024,
                    -0.195 + index // 5 * 0.031,
                    height / 2 + 0.0002,
                ),
            )
        meld_tiles = [
            (face, meld.is_exposed) for meld in melds[seat] for face in meld.tiles
        ]
        for index, (face, exposed) in enumerate(meld_tiles):
            slots["meld", seat, index] = (
                face,
                seat_pose(
                    seat,
                    (index - 9.5) * 0.023,
                    -0.402,
                    height / 2 + 0.0002,
                    tilt=0 if exposed or reveal else np.pi,
                ),
            )
        for index, face in enumerate(flowers[seat]):
            slots["flower", seat, index] = (
                face,
                seat_pose(seat, (index + 2) * 0.023, -0.402, height / 2 + 0.0002),
            )
    return slots


def bind_tiles(previous, desired, deck, fixed=None):
    """Keep wall IDs fixed and retain existing tile instances wherever possible."""
    result = dict(fixed or {})
    remaining = set(previous.values()) - set(result.values())
    for key, (face, _) in desired.items():
        if (
            key not in result
            and previous.get(key) in remaining
            and deck[previous[key]] == face
        ):
            result[key] = previous[key]
            remaining.remove(previous[key])
    same_zone = defaultdict(list)
    for key, tile in reversed(tuple(previous.items())):
        if tile in remaining:
            same_zone[key[:2], deck[tile]].append(tile)
    for key, (face, _) in desired.items():
        candidates = same_zone[key[:2], face]
        if key not in result and candidates:
            tile = candidates.pop()
            result[key] = tile
            remaining.remove(tile)
    by_face = defaultdict(list)
    for tile in sorted(remaining, reverse=True):
        by_face[deck[tile]].append(tile)
    for key, (face, _) in desired.items():
        if key not in result:
            if not by_face[face]:
                raise ValueError(f"Tile inventory diverged for {tiles.name(face)}")
            result[key] = by_face[face].pop()
    if any(by_face.values()) or len(result) != len(deck):
        raise ValueError("Every tile must have one location")
    return result


def describe(events):
    labels = []
    for event in events:
        kind, seat, tile = (event[key] for key in ("type", "player", "tile"))
        if kind == "PASS":
            continue
        if kind == "ROUND_DRAW":
            labels.append("Wall exhausted")
            continue
        action = "draws" if kind == "DRAW" else kind.lower()
        hidden = event.get("private") or event.get("kind") == "AN_KONG"
        face = "" if tile is None or hidden else f" {ENGINE_FACES[tile]}"
        labels.append(f"{SEATS[seat]} {action}{face}")
    return "  |  ".join(labels)


def write_frame(writer, scene, title, detail=""):
    frame = cv2.cvtColor(scene.rgb(PLAYER_CAMERA, *SIZE), cv2.COLOR_RGB2BGR)
    cv2.rectangle(frame, (0, 0), (SIZE[0], 59), (20, 32, 29), -1)
    cv2.putText(
        frame,
        title,
        (18, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        detail,
        (18, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (195, 225, 212),
        1,
        cv2.LINE_AA,
    )
    if writer is not None:
        writer.write(frame)
    return frame


def set_poses(scene, poses):
    for tile, pose in poses.items():
        joint = scene.model.joint(f"tile_{tile}_free")
        address = joint.qposadr.item()
        scene.data.qpos[address : address + 7] = pose
        velocity = joint.dofadr.item()
        scene.data.qvel[velocity : velocity + 6] = 0
    mujoco.mj_kinematics(scene.model, scene.data)


def animate(scene, writer, poses, title, detail="", frames=7, lift=0.04):
    moving = [
        (tile, scene.tile_pose(tile), pose)
        for tile, pose in poses.items()
        if not np.allclose(scene.tile_pose(tile), pose, atol=1e-7)
    ]
    if not moving:
        return
    paths = []
    for tile, source, target in moving:
        rotations = Rotation.from_quat(np.roll([source[3:], target[3:]], -1, axis=1))
        paths.append((tile, source[:3], target[:3], Slerp([0, 1], rotations)))
    for fraction in np.linspace(1 / frames, 1, frames):
        positions = {}
        for tile, start, end, rotation in paths:
            xyz = start + (end - start) * fraction
            xyz[2] += lift * np.sin(np.pi * fraction)
            positions[tile] = np.r_[xyz, np.roll(rotation(fraction).as_quat(), 1)]
        set_poses(scene, positions)
        write_frame(writer, scene, title, detail)


def arm_transfer(
    writer,
    scene,
    backend,
    seat,
    face,
    identity,
    *,
    claim=False,
    pickup=PICKUP,
    release=RELEASE,
    rest_joints=None,
):
    """Move the discarded tile by physical contact on the same table."""
    title = (
        f"Robot collects the claimed {face}"
        if claim
        else f"{SEATS[seat]} discards {face}"
    )
    if claim:
        title += " | transfer pad"
    rotation = [1, 0, 0, 0]
    if rest_joints is not None:
        base = scene.data.body(backend.side + "_base").xpos
        dx, dy = np.asarray(pickup[:2]) - base[:2]
        rotation = np.roll(Rotation.from_euler("z", np.arctan2(dy, dx)).as_quat(), 1)
    animate(
        scene,
        writer,
        {identity: np.array([*pickup, *rotation])},
        title,
        "The selected tile slides to the arm pickup pad",
        frames=12,
    )
    scene.step(0.2)
    pose = scene.tile_pose(identity)
    tile = TileState(identity, pose[:3], pose[3:], face)
    last_frame = -1.0

    def record():
        nonlocal last_frame
        if scene.data.time - last_frame >= 1 / FPS:
            last_frame = scene.data.time
            write_frame(
                writer,
                scene,
                title,
                "SO-101 lifts the tile and places it on the release pad",
            )

    backend.record_frame = record
    try:
        result = backend.pick_place(tile, release)
        if rest_joints is not None and result["placement_success"]:
            backend.arm.move_joints(rest_joints, 1.2)
            result["forbidden_collision_steps"] = backend.forbidden_steps
            result["joint_limit_violation_steps"] = backend.limit_violations
    finally:
        backend.record_frame = None
    if not (
        result["grasp_success"]
        and result["placement_success"]
        and not result["forbidden_collision_steps"]
        and not result["joint_limit_violation_steps"]
    ):
        raise RuntimeError(f"{title} failed physical verification")
    return {"seat": seat, "face": face, **result}


def robot_rack(bound):
    return sorted((key, tile) for key, tile in bound.items() if key[:2] == ("hand", 0))


def keep_robot_rack_order(bound, slots, fixed, deck):
    """Retain the surviving physical tiles in their existing relative order."""
    positions = sorted(key for key in slots if key[:2] == ("hand", 0))
    remaining = Counter(slots[key][0] for key in positions)
    reserved = set(fixed.values())
    faces = []
    for _, tile in robot_rack(bound):
        face = deck[tile]
        if tile not in reserved and remaining[face]:
            key = positions[len(faces)]
            fixed[key] = tile
            faces.append(face)
            remaining[face] -= 1
    faces.extend(sorted(remaining.elements()))
    for key, face in zip(positions, faces, strict=True):
        slots[key] = face, slots[key][1]


def robot_claim_tiles(bound, state, event, deck):
    """Return exact tile IDs for the new meld and the gaps it makes in the rack."""
    meld = state.melds[0][-1]
    first = sum(len(group.tiles) for group in state.melds[0][:-1])
    from_seat = event["from"]
    incoming = bound["discard", from_seat, len(state.discards[from_seat])]
    needed = Counter(meld.tiles)
    needed[deck[incoming]] -= 1
    rack = robot_rack(bound)
    center = (len(rack) - 1) / 2
    selected = []
    for key, tile in sorted(rack, key=lambda row: (abs(row[0][2] - center), row[0][2])):
        if needed[deck[tile]] > 0:
            selected.append((key, tile))
            needed[deck[tile]] -= 1
    if any(needed.values()):
        raise ValueError("The rendered robot rack cannot supply the engine's claim")
    ids = [incoming, *(tile for _, tile in selected)]
    fixed = {}
    for index, face in enumerate(meld.tiles, start=first):
        tile = next(tile for tile in ids if deck[tile] == face)
        ids.remove(tile)
        fixed["meld", 0, index] = tile
    return incoming, selected, fixed


def render_hand(
    seed, out, *, arm_every_discard=False, robot_strategy=False, claim_pad=False
):
    deck = wall.shuffled_wall(Random(seed))
    layout = LackReplayLayout() if robot_strategy else None
    config = layout.config if layout else table_config(stage="walls", seed=seed)
    starting_hands = [[], [], [], []]
    if layout:
        initial_poses = []
        bound = {}
        for tile in range(64):
            seat = (tile // 4) % 4
            slot = len(starting_hands[seat])
            starting_hands[seat].append(deck[tile])
            initial_poses.append(layout.racks[seat][slot])
            bound["hand", seat, slot] = tile
        wall_indices = list(range(64, len(deck)))
        bound.update({("wall", i): tile for i, tile in enumerate(wall_indices)})
        if len(layout.wall) != len(wall_indices):
            raise ValueError("The dealt wall does not fit the LACK fixture")
        wall_poses = np.asarray([*initial_poses, *layout.wall])
        config["tile_poses"] = wall_poses.tolist()
        pickup, release = LACK_PICKUP, LACK_RELEASE
    else:
        wall_poses = np.asarray(config["tile_poses"])
        bound = {("wall", index): index for index in range(len(deck))}
        wall_indices = list(range(len(deck)))
        pickup, release = PICKUP, RELEASE
    config["tile_identities"] = [ENGINE_FACES[face] for face in deck]
    if not layout:
        config["table_rgba"] = [0.42, 0.62, 0.53, 1]
        config["tile_back_layer"] = {"thickness": 0.007, "rgba": [0.34, 0.49, 0.40, 1]}
        config["robot"] = {"mounts": {"left": ARM_MOUNT}}
        scale = config["table_size"][1] / 0.55
        config["camera_overrides"][PLAYER_CAMERA] = camera_toward(
            [0, -0.48 * scale, 0.48 * scale], [0, -0.075 * scale, 0.015 * scale], 42
        )
    if not layout or claim_pad or arm_every_discard:
        config["region_sites"] = {
            "arm_pickup": {
                "pos": [*pickup[:2], 0.0003],
                "size": [0.016, 0.02, 0.0002],
                "rgba": [0.17, 0.52, 0.68, 1],
            },
            "arm_release": {
                "pos": [*release[:2], 0.0003],
                "size": [0.016, 0.02, 0.0002],
                "rgba": [0.65, 0.44, 0.16, 1],
            },
        }
    scene = Scene(config, arms=2 if layout else 1)
    backend = MujocoRobotBackend(scene)
    rest_joints = None
    if layout:
        park = np.array(config["camera_park_joints"])
        rest_joints = park.copy()
        backend.config["grasp_site_height"] = 0.0085
        right = ArmController(scene, "right")
        for arm in (backend.arm, right):
            scene.data.qpos[arm.qadr] = scene.data.ctrl[arm.aids] = park
            park = park.copy()
            park[0] *= -1
        mujoco.mj_forward(scene.model, scene.data)
    writer = cv2.VideoWriter(
        str(out / "hand.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE
    )
    height = config["tile_size"][2]
    transfers = []
    robot_claims = []
    transferred_seats = set()
    turn = 0

    def table_slots(hands, discards, melds, flowers, winner=None):
        if layout:
            return layout.player_slots(
                hands, discards, melds, flowers, wall_poses[wall_indices], winner
            )
        return player_slots(hands, discards, melds, flowers, height, winner)

    def change_wall(faces):
        nonlocal wall_indices
        starts = [
            start
            for start in range(len(wall_indices) - len(faces) + 1)
            if [deck[tile] for tile in wall_indices[start : start + len(faces)]]
            == faces
        ]
        if not starts:
            raise ValueError("Wall order changed outside its ends")
        start = starts[0]
        wall_indices = wall_indices[start : start + len(faces)]

    def display(
        slots,
        title,
        detail,
        frames=7,
        fixed=None,
        compact=False,
        replacement=False,
    ):
        nonlocal bound
        fixed = dict(fixed or {})
        if robot_strategy:
            keep_robot_rack_order(bound, slots, fixed, deck)
        slots.update({("wall", i): (deck[i], wall_poses[i]) for i in wall_indices})
        bound = bind_tiles(bound, slots, deck, fixed)
        targets = {bound[key]: pose for key, (_, pose) in slots.items()}
        if replacement:
            _, drawn_tile = robot_rack(bound)[-1]
            drawn_pose = targets.pop(drawn_tile)
        rack_targets = {}
        if compact:
            rack_targets = {
                tile: targets.pop(tile)
                for _, tile in robot_rack(bound)
                if tile in targets
            }
        animate(
            scene,
            writer,
            targets,
            title,
            detail,
            frames,
        )
        if compact:
            animate(scene, writer, rack_targets, title, detail, frames, lift=0)
        if replacement:
            hold(title, "The surviving tiles are packed together in order", 0.8)
            animate(
                scene,
                writer,
                {drawn_tile: drawn_pose},
                title,
                "Kong: the replacement goes at the end of the compact row",
                frames=16,
            )

    def hold(title, detail, seconds):
        frame = write_frame(writer, scene, title, detail)
        for _ in range(round(FPS * seconds) - 1):
            writer.write(frame)
        return frame

    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open video encoder")
        hold(
            f"{'IKEA LACK' if layout else 'Taiwanese mahjong'} | seed {seed}",
            "Dealt hands | Robot at seat 0 | East starts"
            if robot_strategy
            else "Shuffled wall | Four randomized seats | East deals",
            2,
        )
        steps = game_steps(seed, robot_strategy=robot_strategy)
        state, events = next(steps)
        dealt = starting_hands
        if not layout:
            for start in range(0, 64, 4):
                seat = (start // 4) % 4
                dealt[seat].extend(deck[start : start + 4])
                wall_indices = list(range(start + 4, len(deck)))
                display(
                    table_slots(dealt, state.discards, state.melds, [[], [], [], []]),
                    f"Deal | {SEATS[seat]} takes four tiles",
                    "Four seats | 16 tiles each",
                    frames=6,
                )
        dealt[0].append(deck[64])
        wall_indices = list(range(65, len(deck)))
        display(
            table_slots(dealt, state.discards, state.melds, [[], [], [], []]),
            "Deal | East takes the opening tile",
            "Opening hand has 17 tiles",
        )
        change_wall(state.wall)
        display(
            table_slots(state.hands, state.discards, state.melds, state.flowers),
            "Replace flowers from the wall tail",
            "East starts play",
        )
        for state, events in steps:
            fixed = {}
            claim = None
            for event in events:
                seat = event["player"]
                if (
                    robot_strategy
                    and seat == 0
                    and event["type"] in ("CHI", "PON", "KONG")
                ):
                    claim = event
                if event["type"] in ("DISCARD", "TING"):
                    turn += 1
                    tile_type = event["tile"]
                    identity = next(
                        tile
                        for key, tile in reversed(tuple(bound.items()))
                        if key[:2] == ("hand", seat) and deck[tile] == tile_type
                    )
                    river_slot = ("discard", seat, len(state.discards[seat]) - 1)
                    fixed[river_slot] = identity
                    first_discard = seat not in transferred_seats
                    if arm_every_discard or (first_discard and not robot_strategy):
                        face = ENGINE_FACES[tile_type]
                        print(
                            f"Verifying discard {turn}: {SEATS[seat]} plays {face}",
                            flush=True,
                        )
                        transfers.append(
                            arm_transfer(
                                writer,
                                scene,
                                backend,
                                seat,
                                face,
                                identity,
                                pickup=pickup,
                                release=release,
                                rest_joints=rest_joints,
                            )
                        )
                        transferred_seats.add(seat)
            title = describe(events)
            if not title:
                continue
            change_wall(state.wall)
            slots = table_slots(state.hands, state.discards, state.melds, state.flowers)
            if claim is not None:
                kind = "Pong" if claim["type"] == "PON" else claim["type"].title()
                incoming, selected, meld_slots = robot_claim_tiles(
                    bound, state, claim, deck
                )
                rack_slots = sorted(key[2] + 1 for key, _ in selected)
                face = ENGINE_FACES[deck[incoming]]
                title = f"Robot chooses {kind} on {face}"
                if claim_pad:
                    verified = arm_transfer(
                        writer,
                        scene,
                        backend,
                        0,
                        face,
                        incoming,
                        claim=True,
                        pickup=pickup,
                        release=release,
                        rest_joints=rest_joints,
                    )
                    transfers.append(verified)
                animate(
                    scene,
                    writer,
                    {tile: slots[key][1] for key, tile in meld_slots.items()},
                    title,
                    "Expose the claimed tile and the matching tiles from the rack",
                    frames=20,
                )
                hold(
                    title,
                    f"Gaps at original slots {', '.join(map(str, rack_slots))}",
                    1.4,
                )
                fixed.update(meld_slots)
                before = [tile for _, tile in robot_rack(bound)]
                detail = "Close the gaps without changing the surviving tile order"
                display(
                    slots,
                    title,
                    detail,
                    frames=19,
                    fixed=fixed,
                    compact=True,
                    replacement=kind == "Kong"
                    and any(event["type"] == "DRAW" for event in events),
                )
                after = [tile for _, tile in robot_rack(bound)]
                survivors = [tile for tile in before if tile not in meld_slots.values()]
                if after[: len(survivors)] != survivors or set(after) & set(
                    meld_slots.values()
                ):
                    raise ValueError(
                        "Compacting the robot rack changed the surviving tile order"
                    )
                for key, tile in robot_rack(bound):
                    if not np.allclose(
                        scene.tile_pose(tile)[:3], slots[key][1][:3], atol=1e-5
                    ):
                        raise ValueError(
                            "The rendered robot rack still has an empty slot"
                        )
                robot_claims.append(
                    {
                        "action": kind,
                        "incoming": face,
                        "incoming_seat": claim["from"],
                        "removed_slots": rack_slots,
                        "original_rack_size": len(before),
                        "remaining_slots": len(after),
                        "survivor_order_verified": True,
                        "compact_positions_verified": True,
                        "after_claim_events": [event["type"] for event in events],
                    }
                )
                hold(title, detail, 1.5)
                continue
            policy = (
                "Robot hand-shape policy" if robot_strategy else "Random legal actions"
            )
            detail = f"Discard {turn}  |  Wall {len(state.wall)}  |  {policy}"
            display(
                slots,
                title,
                detail,
                fixed=fixed,
            )
            hold(title, detail, 0.35)
        result = state.result
        winner = result.get("winner")
        title = "Draw | Wall exhausted"
        detail = f"{turn} discards"
        if winner is not None:
            title = f"Hu | {SEATS[winner]} wins | {'Self-draw' if result['self_draw'] else 'Claimed discard'}"
            detail = "Winning hand shown face up"
            slots = table_slots(
                state.hands, state.discards, state.melds, state.flowers, winner
            )
            display(slots, title, detail, frames=15)
            for key, (face, _) in slots.items():
                if key[1] == winner and key[0] in ("hand", "meld"):
                    pose = scene.tile_pose(bound[key])
                    if (
                        Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()[2, 2]
                        < 0.99
                    ):
                        raise RuntimeError(
                            f"Winning tile {tiles.name(face)} did not face up"
                        )
        if winner is not None:
            detail = "Concealed tiles: " + " ".join(
                ENGINE_FACES[face] for face in result["hand"]
            )
            final = hold(title, detail, 5)
        else:
            final = hold(title, detail, 4)
        if not cv2.imwrite(str(out / "result.png"), final):
            raise RuntimeError("Could not save the final hand image")
    finally:
        writer.release()
        scene.close()

    report = {
        "seed": seed,
        "table": "IKEA LACK" if layout else "generic",
        "table_size_m": config["table_size"],
        "arm_mounts_m": config["robot"]["mounts"],
        "video_camera": PLAYER_CAMERA,
        "arm_every_discard": arm_every_discard,
        "arm_uses_same_table_as_play": True,
        "discard_count": turn,
        "result": result,
        "winning_faces": [ENGINE_FACES[face] for face in result.get("hand", [])],
        "arm_transfers": transfers,
        "robot_strategy": robot_strategy,
        "robot_claims": robot_claims,
        "events": state.events,
    }
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/random_hand"))
    parser.add_argument(
        "--arm-every-discard",
        action="store_true",
        help="Verify each discard at the SO-101 transfer station",
    )
    parser.add_argument(
        "--robot-strategy",
        action="store_true",
        help="Use the same rule-based policy for seat 0 throughout",
    )
    parser.add_argument(
        "--claim-pad",
        action="store_true",
        help="Verify the arm's transfer of each claimed tile at the pad",
    )
    args = parser.parse_args()
    if args.claim_pad and not args.robot_strategy:
        parser.error("--claim-pad requires --robot-strategy")
    out = args.output_dir / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Recording the complete hand to {out / 'hand.mp4'}", flush=True)
    render_hand(
        args.seed,
        out,
        arm_every_discard=args.arm_every_discard,
        robot_strategy=args.robot_strategy,
        claim_pad=args.claim_pad,
    )
    print(f"Video ready: {out / 'hand.mp4'}", flush=True)


if __name__ == "__main__":
    main()
