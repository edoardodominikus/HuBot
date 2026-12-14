"""Render the live multiplayer table from its public tile positions in CPU MuJoCo."""

import json

import cv2
import mujoco
import numpy as np
import yaml
from engine.tiles import full_wall
from scipy.spatial.transform import Rotation, Slerp

from demos.flip_tile_sim import FLAT_FOR_FLIP, balls, ft
from demos.lack_replay_layout import PLAYER_BUFFER, PLAYER_CAMERA, LackReplayLayout
from demos.lack_setup import camera_toward
from demos.player_contact import slide_refill, transfer
from scripts.d435i_table_pose import TABLE_TO_MARKER
from scripts.real_arm_model import ARM_FILES, CPR, WS, RealArmModel
from xlerobot_mahjong.engine_player import ENGINE_FACES
from xlerobot_mahjong.perception import CameraCalibration
from xlerobot_mahjong.robot import ArmController
from xlerobot_mahjong.scene import ROOT, Scene
from xlerobot_mahjong.table_slots import TileMove, racks, wall_interval


class PlayerCameras:
    def __init__(self, *, profile="symmetric"):
        if profile not in ("raised", "measured", "fixed", "symmetric", "symmetric105"):
            raise ValueError(f"Unknown simulated camera profile: {profile}")
        self.short_slide = profile == "symmetric"
        self.streams = True
        self.active_views = lambda: ("table", "left", "right")
        self.layout = LackReplayLayout(symmetric_sides=profile == "symmetric")
        self.layout.seat_rivers = True
        # Number the physical stacks from the near end beside the right arm.
        bottoms = [p for p in self.layout.wall if p[2] < 0.014]
        near_count = sum(
            p.get("wall_name") == "near" and p.get("level") == 0
            for p in self.layout.config["player_placements"]
        )
        self.stacks = [*reversed(bottoms[:near_count]), *bottoms[near_count:]]
        if profile == "symmetric":
            # Separate the rear reserve row so a single layer remains visible.
            for pose in self.stacks[31:]:
                pose[0] = 0.225
        # Leave jaw clearance at the first stack, along the transfer path
        # and beside the right wrist. Keep all 40 physical stacks.
        self.stacks[0][1] = -0.135
        self.stacks[0][3:] = np.roll(Rotation.from_matrix(FLAT_FOR_FLIP).as_quat(), 1)
        for pose in self.stacks[1:near_count]:
            pose[0] = 0.025
        for pose in self.stacks[near_count : near_count + 6]:
            pose[0] += 0.070
        self.trails = {side: [] for side in ("left", "right")}
        self.sensor_views = {}
        self.last_wall_read = ""
        self.game_id = None
        self.river_baseline = None
        config = self.layout.config
        config["camera_overrides"]["motion_overview"] = camera_toward(
            [-0.35, -0.04, 0.50], [-0.075, 0, 0.055], 70
        )
        config["shadow_size"] = 1024
        config["tile_identities"] = [ENGINE_FACES[t] for t in full_wall()]
        self.ball_pins = dict(balls(0.0015), friction=1.0)
        config["robot"].update(jaw_pins=self.ball_pins, jaw_pins_arms=["left"])
        self.last_grasp = {}
        # Simulated mount candidate from the visibility sweep, in the arm frame.
        setup = json.loads((ROOT / "configs/stand_setup.json").read_text())
        path = ROOT / setup["table_calibration"]
        saved = json.loads(path.read_text())
        corrections = yaml.safe_load(
            (ROOT / "configs/real_arm_corrections.yaml").read_text()
        )
        dx, dy = corrections["overhead_to_arm_offset_mm"][
            f"{path.parent.name}/{path.name}"
        ]
        x, y, z = saved["camera_position_in_marker_m"]
        lens = np.array([y, -x, z]) + np.array([dx, dy, 0]) / 1000
        if profile.startswith("symmetric"):
            # Use the measured RGB optical center in the marker frame.
            lens = np.array([y, -x, z])
        self.rgb_size = tuple(saved["rgb_size_px"])
        self.rgb_intrinsic = np.asarray(saved["camera_matrix"])
        # Render overscan and remap to the measured principal point and focal lengths.
        self.render_size = (self.rgb_size[0] + 32, self.rgb_size[1] + 64)
        fovy = np.degrees(
            2 * np.arctan(self.render_size[1] / (2 * self.rgb_intrinsic[1, 1]))
        )
        if profile != "raised":
            # OpenCV is right/down/forward. MuJoCo expects right/up/back.
            rotation = np.asarray(saved["marker_to_camera_rotation"]) @ TABLE_TO_MARKER
            player_view = dict(
                pos=lens.tolist(),
                xyaxes=np.r_[rotation[0], -rotation[1]].tolist(),
                fovy=fovy,
            )
        else:
            player_view = camera_toward(
                lens + [0.100, -0.050, 0.100], [-0.060, 0, 0], fovy
            )
        config["camera_overrides"][PLAYER_CAMERA] = player_view
        for seat in range(4):
            axes = Rotation.from_euler("z", seat * np.pi / 2).apply(
                [[0, -1, 0], [1, 0, 0]]
            )
            for suffix, height in (("", 0.65), ("_alt", 0.58)):
                config["camera_overrides"][f"river_{seat}{suffix}"] = {
                    "pos": [0, 0, height],
                    "xyaxes": axes.flatten().tolist(),
                    "fovy": 51 if suffix else 47,
                }
        self.models = {side: RealArmModel(arm=side) for side in ("left", "right")}
        if profile.startswith("symmetric"):
            if profile == "symmetric":
                self.models["left"].base[1] = 0.185
            self.models["right"].base = self.models["left"].base * [1, -1, 1]
        for side, model in self.models.items():
            config["robot"]["mounts"][side] = model.base.tolist()
        self.scene = Scene(config, arms=2)
        model = self.scene.model
        self.materials = [model.material("face_" + f).id for f in ENGINE_FACES]
        self.faces = [model.geom(f"tile_{i}_face").id for i in range(config["count"])]
        self.addresses = [
            model.joint(f"tile_{i}_free").qposadr.item() for i in range(config["count"])
        ]
        self.arms = {}
        self.parks = {}
        for side in ("left", "right"):
            arm = ArmController(self.scene, side)
            model = self.models[side]
            directory = (WS / ARM_FILES[side][2]).parent
            motion_profile = json.loads((directory / "motion.json").read_text())
            raw_limits = motion_profile["validated_ranges_raw"]
            grip_zero = yaml.safe_load((ROOT / ARM_FILES[side][0]).read_text())[
                "joints"
            ]["gripper"]["raw_at_zero"]
            ranges = np.vstack(
                [model.limits(0), (np.array(raw_limits["gripper"]) - grip_zero) / CPR]
            )
            arm.limits[:, 0] = np.maximum(arm.limits[:, 0], ranges[:, 0])
            arm.limits[:, 1] = np.minimum(arm.limits[:, 1], ranges[:, 1])
            poses = json.loads((directory / "poses.json").read_text())
            key = "rest_folded" if side == "left" else "raise_test"
            park = arm.validate(
                np.clip(
                    np.r_[model.q(poses[key]["raw"]), 0.5],
                    arm.limits[:, 0] + 0.002,
                    arm.limits[:, 1] - 0.002,
                )
            )
            if profile in ("fixed", "symmetric105") and side == "left":
                # Simulation only. Selected by scripts.search_player_park on the opening rack.
                park = arm.validate(np.r_[-0.95, -0.55, -0.50, -0.60, park[4:]])
            if profile == "symmetric" and side == "left":
                park = arm.validate(np.r_[-1.70, -0.45, -0.90, -0.65, park[4:]])
            if profile.startswith("symmetric") and side == "right":
                park = arm.validate(np.r_[0.88, -0.55, -0.50, -0.60, park[4:]])
            self.arms[side] = arm
            self.parks[side] = park
            self.scene.data.qpos[arm.qadr] = park

    def wall_pose(self, stack, layers):
        pose = self.stacks[stack].copy()
        pose[2] += (layers - 1) * self.scene.config["tile_size"][2]
        return pose

    def arrange(self, g, occupied_wall=()):
        if self.game_id != g.game_id:
            self.game_id = g.game_id
            self.last_wall_read = ""
            for trail in self.trails.values():
                trail.clear()
            self.layout.public_positions.clear()
            self.layout.group_positions.clear()
            self.river_baseline = None
        for side, arm in self.arms.items():
            self.scene.data.qpos[arm.qadr] = self.parks[side]
        winner = (g.result or {}).get("winner")
        hands = racks(g)
        head, tail = wall_interval(g)
        wall = [
            self.wall_pose(stack, level)
            for stack in range(head // 2, (tail + 1) // 2)
            for level in range(1, 1 + min(2 * stack + 2, tail) - max(2 * stack, head))
        ]
        slots = self.layout.player_slots(
            hands, g.discards, g.melds, g.flowers, [*wall, *occupied_wall], winner
        )
        indices = {}
        tiles = []
        for (kind, seat, index), (face, pose) in slots.items():
            hidden = kind == "hand" and seat not in (0, winner)
            if kind == "meld" and seat not in (0, winner):
                exposed = [m.is_exposed for m in g.melds[seat] for _ in m.tiles]
                hidden = not exposed[index]
            indices[kind, seat, index] = len(tiles)
            tiles.append((None if hidden else face, pose))
        tiles.extend((None, pose) for pose in wall)
        for i, address in enumerate(self.addresses):
            face, pose = tiles[i] if i < len(tiles) else (None, [0, 0, -2, 1, 0, 0, 0])
            self.scene.data.qpos[address : address + 7] = pose
            self.scene.model.geom_matid[self.faces[i]] = (
                -1 if face is None else self.materials[face]
            )
        mujoco.mj_forward(self.scene.model, self.scene.data)
        for seat, groups in enumerate(g.melds):
            offset = 0
            for n, group in enumerate(groups):
                for i in range(len(group.tiles)):
                    indices["group", seat, n, i] = indices["meld", seat, offset + i]
                offset += len(group.tiles)
        return indices

    def observe_stack(self, stack, layers):
        """Measure the exposed top in depth around the designated wall cell."""
        camera = "river_0"
        depth = self.scene.depth(camera, 960, 720)
        cal = CameraCalibration.from_mujoco(
            self.scene.model, self.scene.data, camera, 960, 720
        )
        base = self.stacks[stack]
        thickness = 2 * self.layout.half_size[2]
        plane = base[2] - thickness / 2 + layers * thickness if layers else 0
        height = cal.world_from_camera[2, 3] - depth
        uv = cal.world_to_pixel([[*base[:2], plane]])[0].round().astype(int)
        x, y = uv
        if not layers:
            if np.mean(abs(height[y - 5 : y + 6, x - 5 : x + 6]) < 0.003) < 0.85:
                raise ValueError("Depth did not confirm an empty stack")
            return
        # Connected top surface in a narrow search window. The expected
        # stack centre selects the component, its pixels provide the grasp XY.
        radius = int(
            np.ceil(0.022 * cal.intrinsic[0, 0] / (cal.world_from_camera[2, 3] - plane))
        )
        patch = height[y - radius : y + radius + 1, x - radius : x + radius + 1]
        mask = (abs(patch - plane) < 0.0025).astype(np.uint8)
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        region = labels[radius, radius]
        scale = (cal.world_from_camera[2, 3] - plane) / cal.intrinsic[0, 0]
        area = stats[region, cv2.CC_STAT_AREA] * scale**2
        expected = 4 * np.prod(self.layout.half_size[:2])
        if not region or not 0.70 * expected < area < 1.30 * expected:
            raise ValueError("Cannot resolve a single tile top at the expected layer")
        surface_z = float(np.median(patch[labels == region]))
        pixel = centroids[region] + uv - radius
        center = cal.pixel_to_plane([pixel], surface_z)[0]
        pose = base.copy()
        pose[:3] = center - [0, 0, thickness / 2]
        return pose

    def wall_read(self, stack, layers):
        while True:
            try:
                pose = self.observe_stack(stack, layers)
                if pose is None:
                    self.last_wall_read = (
                        f"Overhead depth confirmed wall stack {stack + 1} is empty."
                    )
                else:
                    x, y, z = pose[:3] * 1000
                    self.last_wall_read = (
                        f"Overhead depth found layer {layers} of stack {stack + 1}. "
                        f"Tile centre in table coordinates ({x:.0f}, {y:.0f}, {z:.0f}) mm."
                    )
                return pose
            except ValueError as exc:
                self.last_wall_read = f"Wall stack {stack + 1} unconfirmed. {exc}."
                yield (
                    (0, f"Check wall stack {stack + 1} and rescan · {exc}"),
                    self.images(),
                )

    def remember_rivers(self):
        self.river_baseline = self.scene.depth("river_0", 960, 720)

    def offered_position(self):
        if self.river_baseline is None:
            raise ValueError("No prior river observation for this hand.")
        now = self.scene.depth("river_0", 960, 720)
        cal = CameraCalibration.from_mujoco(
            self.scene.model, self.scene.data, "river_0", 960, 720
        )
        centers = np.array(self.layout.river_grid)
        pixels = cal.world_to_pixel(
            np.c_[centers, np.full(len(centers), 2 * self.layout.flat_z)]
        )

        # This fixed camera looks straight down, so depth differences are heights.
        # A discard changes exposed tabletop into one flat tile at the same XY.
        table_depth = self.scene.data.cam_xpos[self.scene.model.camera("river_0").id, 2]
        tile_depth = table_depth - 2 * self.layout.flat_z
        candidates = []
        for xy, (x, y) in zip(centers, pixels.round().astype(int)):
            patch = np.s_[y - 9 : y + 10, x - 9 : x + 10]
            was_table = np.abs(self.river_baseline[patch] - table_depth) < 0.003
            is_tile = np.abs(now[patch] - tile_depth) < 0.003
            if np.mean(was_table & is_tile) > 0.65:
                candidates.append(xy)
        if len(candidates) != 1:
            raise ValueError(
                f"River camera found {len(candidates)} new positions. Expected one."
            )
        xy = candidates[0]
        seat = self.layout.river_owner(xy)
        return seat, xy

    @staticmethod
    def slot_visibility(cal, depth, points):
        """Compare measured optical depth with the plane of each calibrated slot."""
        points = np.asarray(points)
        z = ((points - cal.world_from_camera[:3, 3]) @ cal.world_from_camera[:3, :3])[
            :, 2
        ]
        pixels = cal.world_to_pixel(points).round().astype(int)
        status = []
        for (x, y), distance in zip(pixels, z):
            if not (1 <= x < depth.shape[1] - 1 and 1 <= y < depth.shape[0] - 1):
                status.append("outside frame")
                continue
            delta = np.median(depth[y - 1 : y + 2, x - 1 : x + 2]) - distance
            if not np.isfinite(delta):
                status.append("unknown depth")
            elif delta < -0.004:
                status.append("occluded")
            elif delta > 0.004:
                status.append("behind slot")
            else:
                status.append("surface visible")
        return status

    def rack_frame(self, points):
        m, d = self.scene.model, self.scene.data
        raw = CameraCalibration.from_mujoco(m, d, PLAYER_CAMERA, *self.render_size)
        cal = CameraCalibration(self.rgb_intrinsic, raw.world_from_camera)
        transform = cal.intrinsic @ np.linalg.inv(raw.intrinsic)
        rgb, depth = self.scene.rgbd(PLAYER_CAMERA, *self.render_size)
        rgb = cv2.warpPerspective(rgb, transform, self.rgb_size)
        depth = cv2.warpPerspective(
            depth, transform, self.rgb_size, flags=cv2.INTER_NEAREST
        )
        # Sample the interior of each face. Empty slots look through to the background.
        offsets = np.array(
            [
                [0, y, z]
                for y in np.linspace(-0.008, 0.008, 5)
                for z in np.linspace(-0.011, 0.011, 5)
            ]
        )
        status = []
        for point in points:
            samples = self.slot_visibility(cal, depth, point + offsets)
            if "outside frame" in samples:
                state = "outside frame"
            elif samples.count("occluded") >= 3:
                state = "occluded"
            elif samples.count("surface visible") >= 20:
                state = "surface visible"
            elif samples.count("behind slot") >= 20:
                state = "behind slot"
            else:
                state = "unknown depth"
            status.append(state)
        # Rectify the same RGB frame into a front view of the rack for YOLO.
        # +Y is camera left. Keep the original image for the player view.
        x, y, z = np.mean(points, axis=0)
        corners = [
            [x, y + a, z + b]
            for a, b in ((0.2, 0.02), (-0.2, 0.02), (-0.2, -0.02), (0.2, -0.02))
        ]
        warp = cv2.getPerspectiveTransform(
            cal.world_to_pixel(corners).astype(np.float32),
            np.float32([[0, 72], [960, 72], [960, 168], [0, 168]]),
        )
        rack = cv2.warpPerspective(rgb, warp, (960, 240))
        # Lift shadows on the upright faces without changing the sensor frame.
        rack = cv2.LUT(rack, (255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8))
        centers = cv2.perspectiveTransform(cal.world_to_pixel(points)[None], warp)[0]
        return rgb, rack, centers.tolist(), status

    def scan_views(self, game, alternate=False, *, river_only=False, group=None):
        if self.game_id != game.game_id:
            self.arrange(game)
        width, height = 960, 720
        points = [
            p[:3] + [-self.layout.half_size[2], 0, 0] for p in self.layout.racks[0]
        ]
        views = []
        if group is not None:
            seat, index = group
            meld = game.melds[seat][index]
            centers = []
            for i in range(len(meld.tiles)):
                pos = (
                    self.layout.robot_meld_rows[index][i]
                    if seat == 0
                    else self.layout.group_positions[seat, index, i]
                )
                centers.append([*pos[:2], 2 * self.layout.flat_z])
            views = [("meld_reader", centers)]
        elif river_only or game.phase.value == "RESPONSE":
            seat, xy = self.offered_position()
            self.observed_seat = seat
            self.observed_xy = xy.tolist()
            views.append(("public_reader", [[*xy, 2 * self.layout.flat_z]]))
        elif game.phase.value == "ROB_KONG":
            seat, value = game.rob_kong
            self.observed_seat = seat
            # The announced upgrade identifies the exposed Pong on the table.
            index = 0
            for meld in game.melds[seat]:
                if meld.type.value == "PON" and meld.base_tile == value:
                    break
                index += len(meld.tiles)
            xy = self.layout.public_positions["meld", seat, index]
            views.append(("public_reader", [[*xy, 2 * self.layout.flat_z]]))
        result = {}
        self.sensor_views = {}
        for name, centers in views:
            camera = f"river_{seat}"
            if alternate:
                camera += "_alt"
            cal = CameraCalibration.from_mujoco(
                self.scene.model, self.scene.data, camera, width, height
            )
            if group is not None and not meld.is_exposed:
                depth = self.scene.depth(camera, width, height)
                pixels = cal.world_to_pixel(centers).round().astype(int)
                observed_z = (
                    self.scene.data.cam_xpos[self.scene.model.camera(camera).id, 2]
                    - depth[pixels[:, 1], pixels[:, 0]]
                )
                if np.any(abs(observed_z - 2 * self.layout.flat_z) > 0.005):
                    raise ValueError(
                        "Depth camera cannot confirm four covered tiles in the Kang."
                    )
                return {}
            rgb, depth = self.scene.rgbd(camera, width, height)
            self.sensor_views[name] = dict(
                camera=camera, visibility=self.slot_visibility(cal, depth, centers)
            )
            result[name] = (
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                cal.world_to_pixel(centers).tolist(),
            )
        if not river_only and group is None:
            pov, rack, centers, visibility = self.rack_frame(points)
            for key, image, slots in (
                ("rack_reader", rack, centers),
                ("hubot_pov", pov, []),
            ):
                self.sensor_views[key] = dict(
                    camera=PLAYER_CAMERA, visibility=visibility
                )
                result[key] = (cv2.cvtColor(image, cv2.COLOR_RGB2BGR), slots)
        return result

    def frames(self, g, pending=None):
        if pending and pending[0] and pending[0].game_id == g.game_id:
            self.arrange(pending[0])
        else:
            indices = self.arrange(g)
            if pending:
                for move in pending[2]:
                    self.scene.set_tile_pose(
                        indices[move.target], self.wall_pose(*move.source[1:])
                    )
        return self.images(all_views=True)

    def images(self, all_views=False):
        if not self.streams:
            return {}
        images = {}
        watching = self.active_views()
        for side, trail in self.trails.items():
            tip = self.models[side].tip(self.arms[side].get_joint_positions()[:5])
            if not trail or np.linalg.norm(tip - trail[-1]) > 0.001:
                trail.append(tip.copy())
                del trail[:-450]
        for name, camera in (
            ("table", "motion_overview"),
            ("left", "left_wrist_cam"),
            ("right", "right_wrist_cam"),
        ):
            if not all_views and name not in watching:
                continue
            rgb = self.scene.rgb(camera, 640, 480)
            if name == "table":
                cal = CameraCalibration.from_mujoco(
                    self.scene.model, self.scene.data, camera, 640, 480
                )
                for side, color in (("left", (0, 225, 245)), ("right", (255, 140, 45))):
                    path = (
                        cal.world_to_pixel(self.trails[side]).round().astype(np.int32)
                    )
                    cv2.polylines(rgb, [path], False, (22, 26, 28), 4, cv2.LINE_AA)
                    cv2.polylines(rgb, [path], False, color, 2, cv2.LINE_AA)
                    cv2.circle(rgb, tuple(path[-1]), 4, color, -1, cv2.LINE_AA)
            ok, image = cv2.imencode(
                ".jpg",
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 83],
            )
            if not ok:
                raise ValueError("Cannot encode game camera")
            images[name] = image.tobytes()
        return images

    def carry(self, side, tile, source, target, *, tip=False, flip=False):
        """Validate a complete physical transfer before displaying its sampled states."""
        self.last_grasp = {}
        frames, self.last_grasp = transfer(
            self, side, tile, source, target, park_after=not flip, tip=tip, flip=flip
        )
        d = self.scene.data
        arm = self.arms[side]
        for stage, positions in frames:
            d.qpos[arm.qadr] = positions[arm.qadr]
            for address in self.addresses:
                d.qpos[address : address + 7] = positions[address : address + 7]
            mujoco.mj_forward(self.scene.model, d)
            yield stage
        if not flip:
            # Finish the small servo settling error at the commanded park.
            d.qpos[arm.qadr] = self.parks[side]
            mujoco.mj_forward(self.scene.model, d)
            yield "parked"

    def draw(self, tile, rack, draw, stack, layers, *, flower=None):
        buffer = self.layout.flat_pose(0, PLAYER_BUFFER, face_down=True)
        yield "Checking right arm contact path", self.images()
        try:
            for stage in self.carry("right", tile, draw, buffer):
                yield (
                    f"Right arm · wall stack {stack + 1}, layer {layers} to buffer · {stage}",
                    self.images(),
                )
        except ValueError as exc:
            yield (
                (
                    0,
                    f"Pass the top tile of wall stack {stack + 1} to the buffer ({exc})",
                ),
                self.images(),
            )
            for images in self.manual_transfer(
                tile, self.scene.tile_pose(tile).copy(), buffer
            ):
                yield "Helper · wall to buffer", images
        yield from self.wall_read(stack, layers - 1)
        buffer = self.scene.tile_pose(tile).copy()
        if flower is not None:
            self.scene.model.geom_matid[self.faces[tile]] = self.materials[flower]
            try:
                for _ in self.carry("left", tile, buffer, rack):
                    yield "Left arm · expose flower", self.images()
            except ValueError:
                yield (
                    (0, "Place the flower from the buffer in the flower row"),
                    self.images(),
                )
                for images in self.manual_transfer(
                    tile, self.scene.tile_pose(tile).copy(), rack
                ):
                    yield "Helper · expose flower", images
            return
        flat = np.r_[
            ft.FLIP_SPOT,
            self.layout.flat_z,
            np.roll(Rotation.from_matrix(FLAT_FOR_FLIP).as_quat(), 1),
        ]
        yield "Checking buffer pickup and flip", self.images()
        try:
            for stage in self.carry("left", tile, buffer, flat, flip=True):
                yield "Left arm · flip station · " + stage, self.images()
        except ValueError as exc:
            yield (0, f"Stand the draw at the flip station ({exc})"), self.images()
            standing = self.layout.racks[0][-1].copy()
            standing[:2] = ft.FLIP_SPOT + [-0.006, 0]
            for images in self.manual_transfer(tile, buffer, standing):
                yield "Helper · stand draw", images
        standing = self.scene.tile_pose(tile).copy()
        yield "Checking rack insertion", self.images()
        try:
            for stage in self.carry("left", tile, standing, rack):
                yield "Left arm · standing tile to rack · " + stage, self.images()
        except ValueError as exc:
            yield (0, f"Insert the standing tile into the rack ({exc})"), self.images()
            for images in self.manual_transfer(tile, standing, rack):
                yield "Helper · insert draw", images

    def manual_transfer(self, tile, source, target):
        """The seated player or helper moves one simulated tile after confirmation."""
        address = self.addresses[tile]
        rotations = Slerp(
            [0, 1], Rotation.from_quat(np.roll([source[3:], target[3:]], -1, axis=1))
        )
        for t in np.linspace(0, 1, 10):
            center = (1 - t) * source[:3] + t * target[:3]
            center[2] += 0.04 * np.sin(np.pi * t)
            self.scene.data.qpos[address : address + 7] = np.r_[
                center, np.roll(rotations(t).as_quat(), 1)
            ]
            mujoco.mj_forward(self.scene.model, self.scene.data)
            yield self.images()

    def shift_rack(self, game, move, bodies, label):
        # A slide changes slot order. Publish every intermediate transfer only
        # after the private rollout has checked all moved tiles and bystanders.
        start = move.target[2]
        row = list(racks(game)[0])
        if (
            not self.short_slide
            or move.source != ("hand", 0, 16)
            or not 13 <= start < 16
            or any(v is None for v in row[start:16])
        ):
            raise ValueError("No supported contiguous slide")
        keys = [("hand", 0, i) for i in range(start, 17)]
        tiles = [bodies[k] for k in keys[1:]]
        goals = self.layout.racks[0][start:16]
        frames, metrics = slide_refill(self, tiles, goals)
        self.last_slide = metrics
        arm = self.arms["left"]
        d = self.scene.data
        for q in frames:
            d.qpos[arm.qadr] = q[arm.qadr]
            for addr in self.addresses:
                d.qpos[addr : addr + 7] = q[addr : addr + 7]
            mujoco.mj_forward(self.scene.model, d)
            yield "Left arm · " + label + " by sliding", self.images()
        d.qpos[arm.qadr] = self.parks["left"]
        mujoco.mj_forward(self.scene.model, d)
        row[start:16] = row[start + 1 : 16] + [move.face]
        game.physical_racks = (tuple(row), *racks(game)[1:])
        for i in range(len(tiles)):
            yield TileMove(0, row[start + i], keys[i + 1], keys[i], "REFILL"), {}

    def movements(self, before, game, moves):
        """Start every moving body at its source, including all members of a meld."""
        if any(move.seat == 0 for move in moves):
            for trail in self.trails.values():
                trail.clear()
        prior = {}
        if before is not None and before.game_id == game.game_id:
            old = self.arrange(before)
            prior = {key: self.scene.tile_pose(i).copy() for key, i in old.items()}
        else:
            self.layout.public_positions.clear()
        after = self.arrange(
            game,
            [self.wall_pose(*m.source[1:]) for m in moves if m.source[0] == "stock"],
        )
        destinations = {key: self.scene.tile_pose(i).copy() for key, i in after.items()}
        bodies = after.copy()
        transfers = []
        for move in reversed(moves):
            tile = bodies.pop(move.target)
            bodies[move.source] = tile
            if move.source[0] == "stock":
                source = self.wall_pose(*move.source[1:])
            elif move.source[0] == "hand":
                source = self.layout.racks[move.seat][move.source[2]]
            else:
                source = prior[move.source]
            if move.target[0] == "hand":
                target = self.layout.racks[move.seat][move.target[2]]
            else:
                target = destinations[move.target]
            self.scene.set_tile_pose(tile, source)
            transfers.append((move, tile, source, target))
        for move, tile, source, target in reversed(transfers):
            if move.source[0] == "hand" and move.seat:
                self.scene.model.geom_matid[self.faces[tile]] = -1
        for move, tile, source, target in reversed(transfers):
            if move.kind in ("DISCARD", "TING"):
                self.remember_rivers()
            name = ENGINE_FACES[move.face]
            group = move.target[0] == "group"
            label = {
                "PON": "Peng",
                "CHI": "Chi",
                "MING_KONG": "Exposed Kang",
                "ADD_KONG": "Added Kang",
                "AN_KONG": "Concealed Kang",
                "REFILL": f"Fill rack slot {move.target[2] + 1}",
                "DRAW": "Draw tile",
                "FLOWER_ROB": "Claim flower",
            }.get(move.kind, "discard " + name)
            if group:
                label += f" · place tile {move.target[3] + 1}"
            if move.source[0] == "stock":
                stack, layers = move.source[1:]
                if move.seat:
                    yield (
                        (
                            ("human_draw", move.seat),
                            f"Draw from wall stack {stack + 1}, layer {layers}",
                        ),
                        self.images(),
                    )
                    if move.kind == "FLOWER":
                        self.scene.model.geom_matid[self.faces[tile]] = self.materials[
                            move.face
                        ]
                    for images in self.manual_transfer(tile, source, target):
                        yield (
                            f"Player {move.seat} · wall stack {stack + 1} to {move.target[0]}",
                            images,
                        )
                else:
                    if move is not moves[0]:
                        yield (
                            (
                                "draw",
                                "Start HuBot to collect the replacement or next draw",
                            ),
                            self.images(),
                        )
                    yield f"Reading wall stack {stack + 1} with depth", self.images()
                    observed = yield from self.wall_read(stack, layers)
                    yield from self.draw(
                        tile,
                        target,
                        observed,
                        stack,
                        layers,
                        flower=move.face if move.kind == "FLOWER" else None,
                    )
                yield move, {}
                continue
            if move.seat == 0:
                try:
                    for _ in self.carry(
                        "left",
                        tile,
                        source,
                        target,
                        tip=move.kind in ("DISCARD", "TING"),
                    ):
                        yield "Left arm · " + label, self.images()
                    yield move, {}
                    continue
                except ValueError as exc:
                    reason = str(exc)
                    if (
                        move.kind == "REFILL"
                        and move is moves[-1]
                        and "Unreachable pose" in reason
                    ):
                        try:
                            yield from self.shift_rack(game, move, bodies, label)
                            continue
                        except ValueError as slide_error:
                            reason += f". {slide_error}"
                    if group and move.source[0] == "discard":
                        buffer = self.layout.flat_pose(0, PLAYER_BUFFER)
                        yield (
                            (0, f"Pass the claimed {name} to the buffer"),
                            self.images(),
                        )
                        for images in self.manual_transfer(
                            tile, self.scene.tile_pose(tile), buffer
                        ):
                            yield "Helper · passing claimed tile to buffer", images
                        try:
                            for _ in self.carry("left", tile, buffer, target):
                                yield "Left arm · buffer to meld", self.images()
                            yield move, {}
                            continue
                        except ValueError as buffer_error:
                            reason = str(buffer_error)
                    label = f"Helper needed · {label} ({reason})"
                    # Resume from the last visible pose if a later leg failed.
                    source = self.scene.tile_pose(tile).copy()
            if group or move.seat == 0:
                yield (move.seat, label), self.images()
            if move.kind != "AN_KONG" and move.target[0] in ("discard", "group"):
                self.scene.model.geom_matid[self.faces[tile]] = self.materials[
                    move.face
                ]
            for images in self.manual_transfer(tile, source, target):
                yield label, images
            yield move, {}
