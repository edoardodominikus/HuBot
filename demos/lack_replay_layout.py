"""Layout for a shuffled hand on the measured dual-arm LACK scene."""

import numpy as np
from scipy.spatial.transform import Rotation

from demos.lack_setup import camera_toward
from demos.lack_taiwanese import face_up, taiwanese_fixture
from demos.left_arm_round import JAW, left_settings

PLAYER_CAMERA = "upright_player"
PICKUP = (-0.078, 0.210, 0.0072)
RELEASE = (-0.031, 0.126, 0.0072)


class LackReplayLayout:
    """Keep the fixture's racks and walls while fitting public tiles as play proceeds."""

    def __init__(self):
        settings = left_settings()
        settings["reserve_wall"] = True
        config = self.config = taiwanese_fixture(settings)
        config["robot"]["jaw_pins"] = JAW["pins"]
        config["table_rgba"] = [0.07, 0.28, 0.17, 1]
        config["camera_overrides"][PLAYER_CAMERA] = camera_toward(
            [-0.48, 0, 0.48], [-0.075, 0, 0.015], 38
        )
        self.racks = [[], [], [], []]
        wall = []
        reserve = []
        for placement in config["player_placements"]:
            zone = placement["zone"]
            pose = np.asarray(placement["pose"])
            if zone == "robot_hand":
                self.racks[0].append(pose)
            elif zone == "other_hand":
                self.racks[placement["seat"]].append(pose)
            elif zone == "wall":
                wall.append((placement["chain_index"], pose))
            elif zone == "reserve_wall":
                reserve.append(pose)
        self.racks[0].append(np.asarray(config["spare_slot_pose"]))
        for rack in self.racks[1:]:
            rack.append(2 * rack[-1] - rack[-2])
        self.wall = [pose for _, pose in sorted(wall)] + reserve
        self.half_size = np.asarray(config["tile_size"]) / 2
        self.flat_z = self.half_size[2] + 0.0002
        axis = np.arange(-0.216, 0.217, 0.024)
        self.grid = [(x, y) for x in axis for y in axis]
        self.public_positions = {}
        self.robot_meld_rows = [
            [
                np.array([-0.151 - 0.037 * row, 0.144 - 0.102 * group - 0.024 * tile])
                for tile in range(4)
            ]
            for row, group in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))
        ]
        self.rack_envelopes = [
            self._footprint(self.flat_pose(seat, pose[:2]))
            for seat, rack in enumerate(self.racks)
            for pose in rack
        ]

    def flat_pose(self, seat, xy, *, face_down=False):
        rotation = face_up(seat)
        if face_down:
            rotation *= Rotation.from_euler("x", np.pi)
        return np.r_[xy, self.flat_z, np.roll(rotation.as_quat(), 1)]

    def _footprint(self, pose):
        axes = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        return pose[:2], np.abs(axes[:2]) @ self.half_size

    def player_slots(self, hands, discards, melds, flowers, wall, winner=None):
        slots = {}
        public = {}
        robot_meld_positions = [
            xy
            for group, row in zip(melds[0], self.robot_meld_rows)
            for xy in row[: len(group.tiles)]
        ]
        for seat, rack in enumerate(self.racks):
            for index, face in enumerate(hands[seat]):
                pose = rack[index]
                if seat == winner:
                    pose = self.flat_pose(seat, pose[:2])
                slots["hand", seat, index] = face, pose
            for index, face in enumerate(discards[seat]):
                public["discard", seat, index] = face, True
            for index, (face, exposed) in enumerate(
                (face, group.is_exposed)
                for group in melds[seat]
                for face in group.tiles
            ):
                public["meld", seat, index] = face, exposed or seat == winner
            for index, face in enumerate(flowers[seat]):
                public["flower", seat, index] = face, True
        self.public_positions = {
            key: xy for key, xy in self.public_positions.items() if key in public
        }
        occupied = [*self.rack_envelopes, *(self._footprint(pose) for pose in wall)]
        occupied.extend(
            self._footprint(self.flat_pose(0, xy))
            for row in self.robot_meld_rows
            for xy in row
        )
        occupied.extend(
            (np.asarray(point[:2]), np.array([0.016, 0.016]))
            for point in (PICKUP, RELEASE)
        )
        occupied.extend(
            self._footprint(self.flat_pose(key[1], xy))
            for key, xy in self.public_positions.items()
        )
        for key, (face, exposed) in public.items():
            kind, seat, index = key
            if kind == "meld" and seat == 0:
                slots[key] = (
                    face,
                    self.flat_pose(
                        seat, robot_meld_positions[index], face_down=not exposed
                    ),
                )
                continue
            if key not in self.public_positions:
                if kind == "discard":
                    local = [
                        -0.018 - 0.032 * (index // 6),
                        0.024 * (index % 6 - 2.5),
                        0,
                    ]
                else:
                    radius = 0.150 if seat == 0 else 0.207
                    offset = (
                        0.108 - index * 0.024
                        if kind == "meld"
                        else -0.156 - index * 0.024
                    )
                    local = [-radius, offset, 0]
                near = Rotation.from_euler("z", seat * np.pi / 2).apply(local)[:2]
                centers, extents = map(np.asarray, zip(*occupied))
                options = np.asarray(self.grid)
                tile_extent = self._footprint(self.flat_pose(seat, near))[1]
                free = np.all(
                    np.any(
                        np.abs(options[:, None] - centers)
                        >= extents + tile_extent + 0.001,
                        axis=2,
                    ),
                    axis=1,
                )
                if not np.any(free):
                    raise ValueError(
                        "No collision-free public tile spot on the LACK tabletop"
                    )
                candidates = options[free]
                xy = candidates[np.argmin(np.linalg.norm(candidates - near, axis=1))]
                self.public_positions[key] = xy
                occupied.append((xy, tile_extent))
            pose = self.flat_pose(
                seat, self.public_positions[key], face_down=not exposed
            )
            slots[key] = face, pose
        return slots
