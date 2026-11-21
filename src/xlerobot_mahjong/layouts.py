"""Count-preserving physical table fixtures, not a Mahjong rules engine."""

from collections import Counter
from copy import deepcopy

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .scene import ROOT

RULESETS = {
    "taiwanese": {"tiles": 144, "stacks": 18, "hand": 16, "flowers": True},
    "riichi": {"tiles": 136, "stacks": 17, "hand": 13, "flowers": False},
}
SEATS = ("east", "south", "west", "north")


def tile_set(flowers=True):
    regular = [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)]
    regular += [f"{rank}z" for rank in range(1, 8)]
    return [tile for tile in regular for _ in range(4)] + (
        [f"{i}f" for i in range(1, 9)] if flowers else []
    )


def table_config(variant="taiwanese", stage="playing", seed=21):
    if variant not in RULESETS or stage not in ("walls", "dealt", "playing"):
        raise ValueError("Unknown ruleset or layout stage")
    rules = RULESETS[variant]
    layout = yaml.safe_load((ROOT / "configs/table_layout.yaml").read_text())
    cfg = deepcopy(yaml.safe_load((ROOT / "configs/simulation.yaml").read_text()))
    cfg.update(
        timestep=layout["timestep"],
        count=rules["tiles"],
        table_size=layout["table_size"],
        seed=seed,
        mahjong_faces=True,
    )
    rng = np.random.default_rng(seed)
    regular = [t for t in tile_set(False)]
    rng.shuffle(regular)
    flowers = [f"{i}f" for i in range(1, 9)] if rules["flowers"] else []
    # Flowers are retained in the wall for the dealt fixture, avoiding a replacement sequence.
    deck = regular + flowers
    placements = []
    pitch = cfg["tile_size"][0] + layout["tile_gap"]
    h = cfg["tile_size"][2]

    def pose(seat, x, y, z, face="up", angle=0):
        yaw = seat * np.pi / 2
        rot = Rotation.from_euler("z", yaw + angle)
        if face != "up":
            rot = rot * Rotation.from_euler("x", np.pi if face == "down" else np.pi / 2)
        xy = Rotation.from_euler("z", yaw).apply([x, y, 0])[:2]
        q = np.roll(rot.as_quat(), 1)
        return np.r_[xy, z, q].tolist()

    def add(identity, seat, zone, p):
        placements.append(
            {"identity": identity, "seat": SEATS[seat], "zone": zone, "pose": p}
        )

    def take():
        if not deck:
            raise ValueError("Fixture consumes more tiles than the set contains")
        return deck.pop(0)

    if stage != "walls":
        if stage == "playing":
            for _ in range(3):
                deck.remove("5p")
            for j in range(3):
                add("5p", 0, "meld", pose(0, 0.245 + j * pitch, -0.33, h / 2 + 0.0002))
        for seat in range(4):
            number = rules["hand"] + int(stage == "dealt" and seat == 0)
            if stage == "playing" and seat == 0:
                number -= 3
            for j in range(number):
                add(
                    take(),
                    seat,
                    "hand",
                    pose(
                        seat,
                        (j - (number - 1) / 2) * pitch,
                        -layout["hand_radius"],
                        cfg["tile_size"][1] / 2 + 0.0002,
                        "upright",
                    ),
                )
        if stage == "playing":
            for seat in range(4):
                for j in range(8):
                    x = (j % 6 - 2.5) * pitch
                    y = -0.135 + (j // 6) * 0.035
                    # A tidy optional river is used for both fixtures. It is a Riichi rule,
                    # not a claim that Taiwanese discards must be ordered in rows of six.
                    add(take(), seat, "discard", pose(seat, x, y, h / 2 + 0.0002))
            for j, tile in enumerate(flowers):
                deck.remove(tile)
                seat = j // 2
                add(
                    tile,
                    seat,
                    "flower",
                    pose(seat, -0.025 + (j % 2) * 0.05, -0.30, h / 2 + 0.0002),
                )

    wall_poses = []
    for seat in range(4):
        for j in range(rules["stacks"]):
            for level in [1, 0]:
                wall_poses.append(
                    (
                        seat,
                        pose(
                            seat,
                            (j - (rules["stacks"] - 1) / 2) * pitch,
                            -layout["wall_radius"],
                            h * (level + 0.5) + 0.0002,
                            "down",
                        ),
                    )
                )
    used = rules["tiles"] - len(deck)
    for identity, (seat, p) in zip(deck, wall_poses[used:], strict=True):
        add(identity, seat, "wall", p)
    assert len(placements) == rules["tiles"]
    assert Counter(p["identity"] for p in placements) == Counter(
        tile_set(rules["flowers"])
    )
    cfg["tile_poses"] = [p["pose"] for p in placements]
    cfg["tile_identities"] = [p["identity"] for p in placements]
    cfg["table_fixture"] = {
        "variant": variant,
        "stage": stage,
        "placements": placements,
        "note": "Illustrative count-preserving snapshot, not a simulated legal deal or gameplay history. Full table manipulation has not been validated.",
    }
    cfg["show_sorting_regions"] = False
    cfg["camera_overrides"] = {
        "overhead": {"pos": [0, 0, 1.25], "xyaxes": [1, 0, 0, 0, 1, 0], "fovy": 50},
        "front": {
            "pos": [0.9, -1.0, 0.9],
            "xyaxes": [0.743, 0.669, 0, -0.369, 0.410, 0.834],
            "fovy": 50,
        },
        "player": {
            "pos": [0, -0.70, 0.13],
            "xyaxes": [1, 0, 0, 0, 0.12, 0.993],
            "fovy": 55,
        },
    }
    return cfg
