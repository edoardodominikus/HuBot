"""Record a randomized four-seat Taiwanese hand and its result in MuJoCo."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

import cv2
import mujoco
import numpy as np
from engine import tiles, wall
from engine.actions import ActionType
from engine.game import acting_players, apply_action, get_legal_actions, new_game
from scipy.spatial.transform import Rotation, Slerp

from demos.lack_setup import camera_toward
from xlerobot_mahjong.layouts import table_config
from xlerobot_mahjong.manipulation import MujocoRobotBackend, TileState
from xlerobot_mahjong.scene import Scene

SIZE = (960, 720)
FPS = 20
SEATS = ("East", "South", "West", "North")
ARM_MOUNT = [-0.465, -0.380, 0.0]
PICKUP = [-0.295, -0.380, 0.0072]
RELEASE = [-0.245, -0.315, 0.007]
ENGINE_FACES = tuple(
    [f"{r}{s}" for s in "msp" for r in range(1, 10)]
    + ["1z", "2z", "3z", "4z", "7z", "6z", "5z"]
    + [f"{r}f" for r in range(1, 9)]
)


def game_steps(seed):
    """Sample legal actions with a seeded random generator and always accept Hu."""
    state = new_game(seed, game_id=f"simulation-{seed}")
    yield state, state.events
    rng = Random(seed)
    while players := acting_players(state):
        seat = players[0]
        choices = get_legal_actions(state, seat)
        win = next((action for action in choices if action.type == ActionType.HU), None)
        state, events = apply_action(state, seat, win or rng.choice(choices))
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


def write_frame(writer, scene, camera, title, detail=""):
    frame = cv2.cvtColor(scene.rgb(camera, *SIZE), cv2.COLOR_RGB2BGR)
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


def animate(scene, writer, poses, title, detail="", frames=7):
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
            xyz[2] += 0.04 * np.sin(np.pi * fraction)
            positions[tile] = np.r_[xyz, np.roll(rotation(fraction).as_quat(), 1)]
        set_poses(scene, positions)
        write_frame(writer, scene, "front", title, detail)


def arm_transfer(writer, scene, backend, seat, face, identity):
    """Move the discarded tile by physical contact on the same table."""
    title = f"{SEATS[seat]} discards {face}"
    animate(
        scene,
        writer,
        {identity: np.array([*PICKUP, 1, 0, 0, 0])},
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
                "front",
                title,
                "SO-101 lifts the tile and places it on the release pad",
            )

    backend.record_frame = record
    try:
        result = backend.pick_place(tile, RELEASE)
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


def render_hand(seed, out, *, arm_every_discard=False):
    deck = wall.shuffled_wall(Random(seed))
    config = table_config(stage="walls", seed=seed)
    wall_poses = np.asarray(config["tile_poses"])
    config["tile_identities"] = [ENGINE_FACES[face] for face in deck]
    config["table_rgba"] = [0.42, 0.62, 0.53, 1]
    config["tile_back_layer"] = {"thickness": 0.007, "rgba": [0.34, 0.49, 0.40, 1]}
    config["robot"] = {"mounts": {"left": ARM_MOUNT}}
    config["region_sites"] = {
        "arm_pickup": {
            "pos": [*PICKUP[:2], 0.0003],
            "size": [0.016, 0.02, 0.0002],
            "rgba": [0.17, 0.52, 0.68, 1],
        },
        "arm_release": {
            "pos": [*RELEASE[:2], 0.0003],
            "size": [0.016, 0.02, 0.0002],
            "rgba": [0.65, 0.44, 0.16, 1],
        },
    }
    config["camera_overrides"]["front"] = camera_toward(
        [-0.42, -1.03, 1.18],
        [-0.035, -0.035, 0],
        43,
    )
    for seat in range(4):
        rotation = Rotation.from_euler("z", seat * np.pi / 2)
        config["camera_overrides"][f"winner_{seat}"] = camera_toward(
            rotation.apply([0, -0.62, 0.55]),
            rotation.apply([0, -0.37, 0]),
            39,
        )
    scene = Scene(config, arms=1)
    backend = MujocoRobotBackend(scene)
    writer = cv2.VideoWriter(
        str(out / "hand.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE
    )
    height = config["tile_size"][2]
    bound = {("wall", index): index for index in range(len(deck))}
    wall_indices = list(range(len(deck)))
    transfers = []
    transferred_seats = set()
    turn = 0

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

    def display(slots, title, detail, frames=7, fixed=None):
        nonlocal bound
        slots.update({("wall", i): (deck[i], wall_poses[i]) for i in wall_indices})
        bound = bind_tiles(bound, slots, deck, fixed)
        animate(
            scene,
            writer,
            {bound[key]: pose for key, (_, pose) in slots.items()},
            title,
            detail,
            frames,
        )

    def hold(title, detail, seconds, camera="front"):
        frame = write_frame(writer, scene, camera, title, detail)
        for _ in range(round(FPS * seconds) - 1):
            writer.write(frame)
        return frame

    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open video encoder")
        hold(
            f"Taiwanese mahjong | seed {seed}",
            "Shuffled wall | Four randomized seats | East deals",
            2,
        )
        steps = game_steps(seed)
        state, events = next(steps)
        dealt = [[], [], [], []]
        for start in range(0, 64, 4):
            seat = (start // 4) % 4
            dealt[seat].extend(deck[start : start + 4])
            wall_indices = list(range(start + 4, len(deck)))
            display(
                player_slots(
                    dealt, state.discards, state.melds, [[], [], [], []], height
                ),
                f"Deal | {SEATS[seat]} takes four tiles",
                "Four seats | 16 tiles each",
                frames=6,
            )
        dealt[0].append(deck[64])
        wall_indices = list(range(65, len(deck)))
        display(
            player_slots(dealt, state.discards, state.melds, [[], [], [], []], height),
            "Deal | East takes the opening tile",
            "Opening hand has 17 tiles",
        )
        change_wall(state.wall)
        display(
            player_slots(
                state.hands, state.discards, state.melds, state.flowers, height
            ),
            "Replace flowers from the wall tail",
            "East starts play",
        )
        for state, events in steps:
            fixed = {}
            for event in events:
                seat = event["player"]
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
                    if first_discard or arm_every_discard:
                        face = ENGINE_FACES[tile_type]
                        print(
                            f"Verifying discard {turn}: {SEATS[seat]} plays {face}",
                            flush=True,
                        )
                        transfers.append(
                            arm_transfer(writer, scene, backend, seat, face, identity)
                        )
                        transferred_seats.add(seat)
            title = describe(events)
            if not title:
                continue
            change_wall(state.wall)
            detail = (
                f"Discard {turn}  |  Wall {len(state.wall)}  |  Random legal actions"
            )
            display(
                player_slots(
                    state.hands, state.discards, state.melds, state.flowers, height
                ),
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
            slots = player_slots(
                state.hands, state.discards, state.melds, state.flowers, height, winner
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
            hold(title, detail, 5)
            final = write_frame(None, scene, f"winner_{winner}", title, detail)
        else:
            final = hold(title, detail, 4)
        if not cv2.imwrite(str(out / "result.png"), final):
            raise RuntimeError("Could not save the final hand image")
    finally:
        writer.release()
        scene.close()

    report = {
        "seed": seed,
        "arm_every_discard": arm_every_discard,
        "arm_uses_same_table_as_play": True,
        "discard_count": turn,
        "result": result,
        "winning_faces": [ENGINE_FACES[face] for face in result.get("hand", [])],
        "arm_transfers": transfers,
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
    args = parser.parse_args()
    out = args.output_dir / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Recording the complete hand to {out / 'hand.mp4'}", flush=True)
    render_hand(args.seed, out, arm_every_discard=args.arm_every_discard)
    print(f"Video ready: {out / 'hand.mp4'}", flush=True)


if __name__ == "__main__":
    main()
