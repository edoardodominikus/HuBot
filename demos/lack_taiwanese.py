"""Taiwanese 16-tile, 144-tile mid-game snapshot on the dual-arm LACK table.

Builds the scene config (both SO-101s, flush clamps, D435i rig) and checks it:
inventory, initial overlaps, settling, arm/tile clearance and that the D435i
frames every robot hand face. Saves overview, RGB and depth images.

    MUJOCO_GL=egl PYTHONPATH=src:. python -m demos.lack_taiwanese
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demos.lack_d435i import configure_rig
from demos.lack_setup import camera_toward, load_fixture
from xlerobot_mahjong.layouts import tile_set
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import ROOT, Scene

# Upright hand tile: local +z (face) toward the seat, local +y up.
UPRIGHT = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
FACE_DOWN = Rotation.from_euler("x", np.pi)
# Concealed hand tile: face down, 30 mm length along X (same as a near-wall stack).
CONCEALED = Rotation.from_euler("z", np.pi / 2) * FACE_DOWN


def seat_turn(seat):
    return Rotation.from_euler("z", seat * np.pi / 2)


def face_up(seat):
    # Glyph top points away from the owner, as a player lays out discards.
    return seat_turn(seat) * Rotation.from_euler("z", -np.pi / 2)


MIRROR = np.diag([1.0, -1.0, 1.0])


def mirror_pose(pose):
    """Place a tile at the reflection of [x y z qw qx qy qz] in the y = 0 plane.

    Its face normal (local z) and glyph up (local y) are reflected, its width axis (local x) is
    flipped to keep a proper rotation: the same tile, not a mirror-image one, at the mirrored spot.
    """
    rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
    q = np.roll(Rotation.from_matrix(MIRROR @ rotation @ np.diag([-1.0, 1.0, 1.0])).as_quat(), 1)
    return [float(pose[0]), -float(pose[1]), float(pose[2]), *q.tolist()]


def mirror_placements(placements):
    """Left-arm layout: the whole table reflected in y = 0. Seat numbers keep their
    meaning (1 = robot's right), so the seats that swapped sides swap labels."""
    for p in placements:
        p["pose"] = mirror_pose(p["pose"])
        if p.get("seat") in (1, 3):
            p["seat"] = 4 - p["seat"]


def taiwanese_fixture(settings=None, rig=None):
    """Scene config plus named placements for the Taiwanese LACK snapshot."""
    settings = settings or yaml.safe_load(
        (ROOT / "configs/lack_taiwanese.yaml").read_text()
    )
    rig = rig or yaml.safe_load((ROOT / "configs/lack_d435i.yaml").read_text())
    player = yaml.safe_load((ROOT / "configs/lack_player.yaml").read_text())
    cfg = load_fixture()
    offset = player["clamp_offset_y"]
    cfg["robot"]["mounts"]["left"][1] += offset
    for part in cfg["mount_preview"]:
        part["pos"][1] += offset
    x, y, z = cfg["robot"]["mounts"]["left"]
    cfg["robot"]["mounts"]["right"] = [x, -y, z]
    cfg["mount_preview"].extend(
        [{**p, "pos": [p["pos"][0], -p["pos"][1], p["pos"][2]]} for p in cfg["mount_preview"]]
    )
    cfg["camera_park_joints"] = player["camera_park_joints"]
    w, length, h = cfg["tile_size"]
    pitch = w + settings["tile_gap_m"]
    edge = -cfg["table_size"][0] / 2
    upright_z = length / 2 + 0.0002
    flat_z = h / 2 + 0.0002

    # Deck: flowers never sit in a hand; the scripted head and tail tiles are fixed.
    rng = np.random.default_rng(settings["seed"])
    deck = tile_set(flowers=True)
    sequence_after_head = list(settings.get("head_sequence", []))   # scripted next draws from the head
    fixed = list(settings["robot_hand"]) + [settings["head_top"], settings["tail_top"], *sequence_after_head]
    opponent_tiles = settings.get("opponent_hand_slots", {})
    fixed.extend(face for slots in opponent_tiles.values() for face in slots.values())
    for tile in fixed:
        deck.remove(tile)
    flowers = [t for t in deck if t.endswith("f")]
    regular = [t for t in deck if not t.endswith("f")]
    rng.shuffle(regular)
    rng.shuffle(flowers)

    placements = []

    def place(tile, zone, xyz, rotation, **extra):
        q = np.roll(rotation.as_quat(), 1)
        placements.append(
            {"tile_type": tile, "zone": zone, "pose": [*map(float, xyz), *q.tolist()], **extra}
        )

    # Robot hand: slots numbered 1 (robot's left, +Y) to 17 (right end, empty).
    hand_x = edge + settings["hand_inward_m"]
    slots = settings["slots"]
    slot_y = [((slots - 1) / 2 - k) * pitch for k in range(slots)]
    # "upright" stands the hand facing the robot (D435i reads it). "concealed"
    # lays it face down, long side pointing at the robot like a wall stack, so
    # the arm only ever needs top-down grips and nobody else sees a face.
    concealed = settings.get("hand_style", "upright") == "concealed"
    hand_rotation = CONCEALED if concealed else UPRIGHT
    hand_z = flat_z if concealed else upright_z
    for k, tile in enumerate(settings["robot_hand"]):
        place(tile, "robot_hand", [hand_x, slot_y[k], hand_z], hand_rotation, slot=k + 1)
    spare = [hand_x, slot_y[-1], hand_z, *np.roll(hand_rotation.as_quat(), 1).tolist()]
    if settings.get("mirror_y"):
        spare = mirror_pose(spare)

    # Opponent hands: 16 upright tiles each, centred on their edge.
    radius = settings["opponent_hand_radius_m"]
    for seat in (1, 2, 3):
        turn = seat_turn(seat)
        assigned = opponent_tiles.get(4 - seat if settings.get("mirror_y") and seat != 2 else seat, {})
        for k in range(16):
            xyz = turn.apply([-radius, (7.5 - k) * pitch, upright_z])
            tile = assigned[k + 1] if k + 1 in assigned else regular.pop()
            place(tile, "other_hand", xyz, turn * UPRIGHT, seat=seat, slot=k + 1)

    for seat, spots in settings["discards"].items():
        for xy in spots:
            place(regular.pop(), "discard", [*xy, flat_z], face_up(int(seat)), seat=int(seat))
    for seat, spots in settings["flowers"].items():
        for xy in spots:
            place(flowers.pop(), "flower", [*xy, flat_z], face_up(int(seat)), seat=int(seat))

    # Wall chain, head first. Stack index counts along the chain; level 1 is the top.
    stacks = []
    for seg in settings["wall_chain"]:
        along_x = seg["axis"] == "x"
        rotation = FACE_DOWN if along_x else Rotation.from_euler("z", np.pi / 2) * FACE_DOWN
        for j in range(seg["stacks"]):
            a = seg["start"] + seg["step"] * j * pitch
            xy = [a, seg["fixed"]] if along_x else [seg["fixed"], a]
            stacks.append((seg["name"], xy, rotation))
    wall_tiles = 2 * len(stacks)
    middle = regular + flowers  # remaining flowers hide inside the wall
    if len(middle) != wall_tiles - 2 - len(sequence_after_head):
        raise ValueError(
            f"Wall chain holds {wall_tiles} tiles but {len(middle) + 2} remain to place"
        )
    rng.shuffle(middle)
    # Keep the first two tiles drawn after the scripted ones (head bottom, next
    # tail top) regular, so this turn needs exactly one flower replacement.
    for index in (0, len(middle) - 1):
        if middle[index].endswith("f"):
            swap = next(i for i, t in enumerate(middle) if not t.endswith("f") and 0 < i < len(middle) - 1)
            middle[index], middle[swap] = middle[swap], middle[index]
    order = [settings["head_top"], *sequence_after_head, *middle, settings["tail_top"]]
    # Draw order along the chain: head stack top, head stack bottom, next stack ...
    # The tail tile is the top of the last stack.
    sequence = []
    for s in range(len(stacks)):
        sequence += [(s, 1), (s, 0)]
    sequence[-2:] = [(len(stacks) - 1, 0), (len(stacks) - 1, 1)]
    for chain_index, ((s, level), tile) in enumerate(zip(sequence, order, strict=True)):
        name, xy, rotation = stacks[s]
        place(
            tile,
            "wall",
            [*xy, (level + 0.5) * h + 0.0002],
            rotation,
            wall_name=name,
            stack=s,
            level=level,
            chain_index=chain_index,
        )

    if settings.get("mirror_y"):
        mirror_placements(placements)
    if settings.get("reserve_wall"):
        reserve = [p for p in placements if p["zone"] in ("discard", "flower")]
        rotation = Rotation.from_euler("z", np.pi / 2) * FACE_DOWN
        for i, p in enumerate(reserve):
            p["zone"] = "reserve_wall"
            p["pose"] = [0.210, (i // 2 - 4) * pitch, (i % 2 + 0.5) * h + 0.0002,
                         *np.roll(rotation.as_quat(), 1).tolist()]
    identities = [p["tile_type"] for p in placements]
    if Counter(identities) != Counter(tile_set(flowers=True)):
        raise ValueError("Taiwanese fixture does not contain exactly one 144-tile set")
    cfg.update(
        timestep=0.001,
        count=len(placements),
        tile_identities=identities,
        tile_poses=[p["pose"] for p in placements],
        player_placements=placements,
        spare_slot_pose=spare,
        taiwanese=settings,
        offscreen_size=[1920, 1440],
        rgbd={"width": rig["rgb"]["resolution"][0], "height": rig["rgb"]["resolution"][1]},
    )
    configure_rig(cfg, rig)
    cfg["camera_overrides"]["table_overview"] = camera_toward(
        [-0.62, -0.42, 0.62], [0.0, 0.0, 0.0], 50
    )
    if concealed:
        # Peek camera: a small camera flush in the tabletop looking straight up.
        # The arm holds a face-down tile over it, so only the robot sees the face.
        px, py = settings["concealed_turn"]["peek_xy_m"]
        cfg["camera_overrides"]["peek_cam"] = camera_toward(
            [px, py, 0.0006], settings["concealed_turn"]["peek_target_m"], 90
        )
        cfg.setdefault("region_sites", {})["peek_window"] = {
            "pos": [px, py, 0.0003],
            "size": [0.012, 0.012, 0.0003],
            "rgba": [0.05, 0.05, 0.06, 1],
        }
    cfg["camera_overrides"]["top_down"] = {
        "pos": [0, 0, 0.95],
        "xyaxes": [0, 1, 0, -1, 0, 0],
        "fovy": 36,
    }
    return cfg


def taiwanese_scene(settings=None, rig=None, park=True):
    """Compiled scene with both arms parked at their camera-clear poses."""
    cfg = taiwanese_fixture(settings, rig)
    scene = Scene(cfg, arms=2)
    arms = {side: ArmController(scene, side) for side in ("left", "right")}
    try:
        scene.step(0.35)
        if park:
            q = np.array(cfg["camera_park_joints"])
            arms["left"].move_joints(q, 1.5)
            q[0] *= -1
            arms["right"].move_joints(q, 1.5)
            scene.step(0.25)
    except BaseException:
        scene.close()
        raise
    return scene, arms


def hand_face_visibility(scene, rgb_size):
    """Fraction of each robot hand face visible to the D435i RGB camera."""
    import mujoco

    from xlerobot_mahjong.perception import CameraCalibration

    width, height = rgb_size
    calibration = CameraCalibration.from_mujoco(scene.model, scene.data, "rgbd", width, height)
    renderer = scene._camera_renderer("rgbd", width, height)
    renderer.enable_segmentation_rendering()
    try:
        segmentation = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    half_w, half_l, half_h = np.array(scene.config["tile_size"]) / 2
    local = np.array(
        [[x * half_w * 0.98, y * half_l * 0.98, half_h + 0.0002] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    )
    out = []
    for i, p in enumerate(scene.config["player_placements"]):
        if p["zone"] != "robot_hand":
            continue
        body = scene.data.body(f"tile_{i}")
        corners = calibration.world_to_pixel(local @ body.xmat.reshape(3, 3).T + body.xpos)
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
        face = scene.model.geom(f"tile_{i}_face").id
        seen = (segmentation[:, :, 0] == face) & (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        out.append(
            {
                "slot": p["slot"],
                "tile_type": p["tile_type"],
                "in_frame": bool(np.all(corners >= 0) and np.all(corners < [width, height])),
                "visible_fraction": float(seen.sum() / max(mask.sum(), 1)),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lack_taiwanese"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cfg = taiwanese_fixture()
    probe = Scene(cfg, arms=2)
    import mujoco

    mujoco.mj_forward(probe.model, probe.data)
    overlaps = [
        (probe.model.geom(c.geom1).name, probe.model.geom(c.geom2).name, float(c.dist))
        for c in probe.data.contact[: probe.data.ncon]
        if c.dist < -0.00001
    ]
    probe.close()

    scene, arms = taiwanese_scene()
    try:
        initial = np.array([p["pose"][:3] for p in cfg["player_placements"]])
        start = np.array([scene.tile_pose(i)[:3] for i in range(cfg["count"])])
        scene.step(1.0)
        final = np.array([scene.tile_pose(i)[:3] for i in range(cfg["count"])])
        settle = np.linalg.norm(final - start, axis=1)
        from_layout = np.linalg.norm(final - initial, axis=1)
        arm_tile = 0
        for c in scene.data.contact[: scene.data.ncon]:
            names = {
                scene.model.body(scene.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)
            }
            if any(n.startswith(("left_", "right_")) for n in names) and any(
                n.startswith("tile_") for n in names
            ):
                arm_tile += 1
        rgb_size = (cfg["rgbd"]["width"], cfg["rgbd"]["height"])
        faces = hand_face_visibility(scene, rgb_size)
        for camera, size in (("table_overview", (1600, 1200)), ("top_down", (1400, 1400))):
            cv2.imwrite(str(out / f"{camera}.png"), cv2.cvtColor(scene.rgb(camera, *size), cv2.COLOR_RGB2BGR))
        color, depth = scene.rgbd("rgbd", *rgb_size)
        cv2.imwrite(str(out / "d435i_rgb.png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        np.save(out / "d435i_depth_m.npy", depth)
        report = {
            "physical_tiles": cfg["count"],
            "zones": dict(Counter(p["zone"] for p in cfg["player_placements"])),
            "wall_stacks": sum(1 for p in cfg["player_placements"] if p["zone"] == "wall") // 2,
            "initial_overlaps": overlaps,
            "max_settle_motion_mm": float(1000 * settle.max()),
            "max_offset_from_layout_mm": float(1000 * from_layout.max()),
            "worst_tile": cfg["player_placements"][int(np.argmax(from_layout))],
            "parked_arm_tile_contacts": arm_tile,
            "hand_faces": faces,
            "min_hand_face_visible": min(f["visible_fraction"] for f in faces),
            "all_hand_faces_in_frame": all(f["in_frame"] for f in faces),
        }
        report["success"] = bool(
            not overlaps
            and report["max_offset_from_layout_mm"] < 3
            and arm_tile == 0
            and report["all_hand_faces_in_frame"]
            and report["min_hand_face_visible"] > 0.9
        )
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        summary = {k: v for k, v in report.items() if k != "hand_faces"}
        print(json.dumps(summary, indent=2))
        return 0 if report["success"] else 1
    finally:
        scene.close()


if __name__ == "__main__":
    raise SystemExit(main())
