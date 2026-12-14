"""Layout for a shuffled hand on the measured dual-arm LACK scene."""

import numpy as np
from scipy.spatial.transform import Rotation

from demos.lack_setup import camera_toward
from demos.lack_taiwanese import face_up, taiwanese_fixture
from demos.left_arm_round import JAW, left_settings

PLAYER_CAMERA = "upright_player"
PLAYER_BUFFER = (-0.068, -0.040)
PICKUP = (-0.078, 0.210, 0.0072)
RELEASE = (-0.031, 0.126, 0.0072)


class LackReplayLayout:
    """Keep the fixture's racks and walls while fitting public tiles as play proceeds."""

    def __init__(self, *, symmetric_sides=False):
        settings = left_settings()
        settings["reserve_wall"] = True
        config = self.config = taiwanese_fixture(settings)
        config["robot"]["jaw_pins"] = JAW["pins"]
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
        if symmetric_sides:
            # Align both side racks including their spare slots, leaving shoulder clearance.
            for seat, shift in ((1, 0.088), (3, 0.065)):
                for pose in self.racks[seat]:
                    pose[0] += shift
        self.wall = [pose for _, pose in sorted(wall)] + reserve
        self.half_size = np.asarray(config["tile_size"]) / 2
        self.flat_z = self.half_size[2] + 0.0002
        axis = np.arange(-0.216, 0.217, 0.024)
        self.grid = [(x, y) for x in axis for y in axis]
        # The outer row stays available for discards after the central river fills.
        # All tile footprints remain inside the 550 mm LACK tabletop.
        self.river_grid = self.grid + [
            p for v in axis for p in ((-0.252, v), (0.252, v), (v, -0.252), (v, 0.252))
        ]
        if symmetric_sides:
            # Keep flowers and melds out of the shoulder shadows.
            self.grid = [(x, y) for x, y in self.grid if x > -0.135 or abs(y) < 0.19]
        # Flowers must avoid the shoulder shadows, the strip behind the rack
        # and the strip behind the right wall. Leave the discard grid unchanged.
        self.flower_grid = (
            [
                (x, y)
                for x, y in self.grid
                if x > -0.17 and (x < 0.16 or y > 0) and abs(x + 0.072) > 0.01
            ]
            if symmetric_sides
            else self.grid
        )
        self.river_owners = np.array([self.river_owner(xy) for xy in self.river_grid])
        self.public_positions = {}
        self.seat_rivers = False
        self.group_positions = {}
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

    @staticmethod
    def river_owner(xy):
        x, y = xy
        if max(abs(x), abs(y)) <= 0.100:
            return int(np.argmax(np.round([-x, -y, x, y], 4)))
        # Four assigned overflow positions per block beyond the central river.
        # Use only calibrated XY, so the camera can attribute the observation.
        col, row = np.rint(np.array(xy) / 0.024).astype(int)
        return int(2 * (row % 2) + col % 2)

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
                if face is None:
                    continue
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
        # A fourth tile added to an earlier Pong changes flat list offsets.
        # Preserve the physical places of every already exposed group.
        meld_ids = {}
        for seat, groups in enumerate(melds):
            offset = 0
            for g, group in enumerate(groups):
                for i in range(len(group.tiles)):
                    meld_ids["meld", seat, offset + i] = (seat, g, i)
                offset += len(group.tiles)
        if self.seat_rivers:
            self.public_positions = {
                k: v for k, v in self.public_positions.items() if k[0] != "meld"
            }
            self.public_positions.update(
                {
                    k: self.group_positions[group]
                    for k, group in meld_ids.items()
                    if group in self.group_positions
                }
            )
        self.public_positions = {
            key: xy for key, xy in self.public_positions.items() if key in public
        }
        occupied = [*self.rack_envelopes, *(self._footprint(pose) for pose in wall)]
        if self.seat_rivers:
            occupied.append(self._footprint(self.flat_pose(0, PLAYER_BUFFER)))
            occupied.extend(
                (np.asarray(base[:2]), np.array([0.043, 0.047]))
                for base in self.config["robot"]["mounts"].values()
            )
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
                options = np.asarray(
                    self.river_grid
                    if self.seat_rivers and kind == "discard"
                    else self.flower_grid
                    if kind == "flower"
                    else self.grid
                )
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
                if self.seat_rivers and kind == "discard":
                    free &= self.river_owners == seat
                    # Use the home quarter before the shared overflow area.
                    center = np.max(np.abs(options), axis=1) < 0.100
                    interior = (
                        np.abs(np.abs(options[:, 0]) - np.abs(options[:, 1])) > 0.004
                    )
                    if np.any(free & center & interior):
                        free &= center & interior
                candidates = options[free]
                if not len(candidates):
                    raise ValueError("The player's discard area is full")
                xy = candidates[np.argmin(np.linalg.norm(candidates - near, axis=1))]
                self.public_positions[key] = xy
                occupied.append((xy, tile_extent))
            pose = self.flat_pose(
                seat, self.public_positions[key], face_down=not exposed
            )
            slots[key] = face, pose
        if self.seat_rivers:
            self.group_positions = {
                group: self.public_positions[k]
                for k, group in meld_ids.items()
                if k in self.public_positions
            }
        return slots
