import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
COLORS = [
    (0.12, 0.65, 0.3, 1),
    (0.85, 0.18, 0.14, 1),
    (0.12, 0.35, 0.85, 1),
    (0.65, 0.22, 0.7, 1),
]


def build_scene(config=None):
    cfg = (
        yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
        if config is None
        else config
    )
    root = ET.Element("mujoco", model="mahjong")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(
        root,
        "option",
        timestep=str(cfg["timestep"]),
        integrator="implicitfast",
        cone="elliptic",
        iterations="100",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(root, "statistic", center="0 0 0.1", extent=".7")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1", dir="0 0 -1", diffuse=".9 .9 .9")
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        size=" ".join(str(v / 2) for v in cfg["table_size"]),
        pos=f"0 0 {-cfg['table_size'][2] / 2}",
        rgba=" ".join(map(str, cfg.get("table_rgba", [0.23, 0.38, 0.32, 1]))),
        friction="1 .01 .001",
    )
    if "table_height" in cfg:
        leg_width = cfg["table_leg_width"]
        leg_height = cfg["table_height"] - cfg["table_size"][2]
        half_x, half_y = (d / 2 - leg_width / 2 for d in cfg["table_size"][:2])
        for i, (x, y) in enumerate(
            [(x, y) for x in (-half_x, half_x) for y in (-half_y, half_y)]
        ):
            ET.SubElement(
                world,
                "geom",
                name=f"table_leg_{i}",
                type="box",
                size=f"{leg_width / 2} {leg_width / 2} {leg_height / 2}",
                pos=f"{x} {y} {-cfg['table_size'][2] - leg_height / 2}",
                rgba=" ".join(map(str, cfg["table_rgba"])),
            )
        ET.SubElement(
            world,
            "geom",
            name="floor",
            type="plane",
            size="2 2 .1",
            pos=f"0 0 {-cfg['table_height']}",
            rgba=".36 .40 .44 1",
        )
    for name, y in (
        [("left", -0.205), ("right", 0.205)]
        if cfg.get("show_sorting_regions", True)
        else []
    ):
        ET.SubElement(
            world,
            "site",
            name=name + "_region",
            type="box",
            pos=f"-.04 {y} .001",
            size=".065 .04 .001",
            rgba=".7 .7 .2 .3",
        )
    for name, region in cfg.get("region_sites", {}).items():
        ET.SubElement(
            world,
            "site",
            name=name,
            type="box",
            **{key: " ".join(map(str, value)) for key, value in region.items()},
        )
    for i, part in enumerate(cfg.get("mount_preview", [])):
        ET.SubElement(
            world,
            "geom",
            name=f"mount_preview_{i}",
            type="box",
            pos=" ".join(map(str, part["pos"])),
            size=" ".join(map(str, part["size"])),
            rgba=".14 .16 .18 1",
            contype="0",
            conaffinity="0",
        )
    for part in cfg.get("sensor_rig_preview", []):
        ET.SubElement(
            world,
            "geom",
            contype="0",
            conaffinity="0",
            **{
                key: " ".join(map(str, value))
                if isinstance(value, list)
                else str(value)
                for key, value in part.items()
            },
        )
    cameras = yaml.safe_load((ROOT / "configs/cameras.yaml").read_text())
    camera_definitions = {**cameras["cameras"], **cfg.get("camera_overrides", {})}
    for name, cam in camera_definitions.items():
        ET.SubElement(
            world,
            "camera",
            name=name,
            **{
                k: " ".join(map(str, v)) if isinstance(v, list) else str(v)
                for k, v in cam.items()
            },
        )
    assets = ET.SubElement(root, "asset")
    for i, suit in enumerate(["bamboo", "characters", "dots", "honors"]):
        ET.SubElement(
            assets,
            "texture",
            name=suit,
            type="2d",
            file=str(ROOT / f"assets/textures/{suit}.png"),
        )
        ET.SubElement(
            assets,
            "material",
            name=suit,
            texture=suit,
            rgba=" ".join(map(str, COLORS[i])),
        )
    if cfg.get("mahjong_faces"):
        for identity in sorted(set(cfg["tile_identities"])):
            default = ROOT / f"assets/textures/mahjong/{identity}.png"
            photo_dir = cfg.get("tile_photo_dir")
            photo = ROOT / photo_dir / default.name if photo_dir else default
            ET.SubElement(
                assets,
                "texture",
                name="face_" + identity,
                type="2d",
                file=str(photo if photo.is_file() else default),
            )
            ET.SubElement(
                assets,
                "material",
                name="face_" + identity,
                texture="face_" + identity,
                rgba="1 1 1 1",
            )
    positions = cfg.get("tile_poses") or random_poses(cfg, cfg["seed"])
    if len(positions) != cfg["count"]:
        raise ValueError("tile_poses must match count")
    for i, pose in enumerate(positions):
        b = ET.SubElement(
            world,
            "body",
            name=f"tile_{i}",
            pos=" ".join(map(str, pose[:3])),
            quat=" ".join(map(str, pose[3:])),
        )
        ET.SubElement(b, "freejoint", name=f"tile_{i}_free")
        ET.SubElement(
            b,
            "geom",
            name=f"tile_{i}_collision",
            type="box",
            size=" ".join(str(v / 2) for v in cfg["tile_size"]),
            mass=str(cfg["tile_mass"]),
            friction=" ".join(map(str, cfg["tile_friction"])),
            condim="4",
            solref=".008 1",
            rgba=" ".join(map(str, cfg.get("tile_rgba", [0.95, 0.93, 0.83, 1]))),
        )
        if "tile_back_layer" in cfg:
            layer = cfg["tile_back_layer"]
            thickness = layer["thickness"]
            if not 0 < thickness < cfg["tile_size"][2]:
                raise ValueError("Tile back layer must be thinner than the tile")
            # Tiny visual overhang prevents coplanar side surfaces. Contacts use
            # the original rigid box and are independent of the color split.
            ET.SubElement(
                b,
                "geom",
                name=f"tile_{i}_back",
                type="box",
                size=f"{cfg['tile_size'][0] / 2 + 0.00002} {cfg['tile_size'][1] / 2 + 0.00002} {thickness / 2}",
                pos=f"0 0 {(thickness - cfg['tile_size'][2]) / 2 - 0.00002}",
                rgba=" ".join(map(str, layer["rgba"])),
                contype="0",
                conaffinity="0",
                mass="0",
            )
        elif cfg.get("mahjong_faces"):
            ET.SubElement(
                b,
                "geom",
                name=f"tile_{i}_back",
                type="box",
                size=f"{cfg['tile_size'][0] * 0.49} {cfg['tile_size'][1] * 0.49} .0001",
                pos=f"0 0 {-cfg['tile_size'][2] / 2 - 0.0001}",
                rgba=".04 .40 .24 1",
                contype="0",
                conaffinity="0",
                mass="0",
            )
        # A colored face is visual only and does not alter the rigid body's collision box.
        ET.SubElement(
            b,
            "geom",
            name=f"tile_{i}_face",
            type="box",
            size=f"{cfg['tile_size'][0] * (0.49 if cfg.get('mahjong_faces') else 0.38)} {cfg['tile_size'][1] * (0.49 if cfg.get('mahjong_faces') else 0.38)} .0001",
            pos=f"0 0 {cfg['tile_size'][2] / 2 + 0.0001}",
            material=(
                "face_" + cfg["tile_identities"][i]
                if cfg.get("mahjong_faces")
                else ["bamboo", "characters", "dots", "honors"][i % 4]
            ),
            contype="0",
            conaffinity="0",
            mass="0",
        )
    return root, cfg


def random_poses(cfg, seed):
    rng = np.random.default_rng(seed)
    poses = []
    radius = np.linalg.norm(np.array(cfg["tile_size"][:2]) / 2)
    for i in range(cfg["count"]):
        for _ in range(10000):
            xy = rng.uniform([-0.12, -0.09], [0.12, 0.09])
            if all(np.linalg.norm(xy - p[:2]) > 2 * radius + 0.005 for p in poses):
                break
        else:
            raise ValueError("Tile count cannot fit without overlap")
        yaw = rng.uniform(-np.pi, np.pi)
        poses.append(
            np.r_[
                xy,
                cfg["tile_size"][2] / 2 + 0.05,
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2),
            ]
        )
    return poses


class Scene:
    def __init__(self, config=None, arms=0, *, add_objects=None):
        root, self.config = build_scene(config)
        if add_objects is not None:
            add_objects(root.find("worldbody"))
        if arms:
            from .robot import attach_arms

            self.model = attach_arms(root, arms, self.config.get("robot"))
        else:
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(root).decode())
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.renderer = None

    def step(self, seconds):
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def reset(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)
        for i, p in enumerate(
            (
                self.config.get("tile_poses")
                or random_poses(
                    self.config, self.config["seed"] if seed is None else seed
                )
            )
        ):
            self.set_tile_pose(i, p)
        mujoco.mj_forward(self.model, self.data)

    def set_tile_pose(self, i, pose):
        j = self.model.joint(f"tile_{i}_free")
        self.data.qpos[j.qposadr[0] : j.qposadr[0] + 7] = pose
        self.data.qvel[j.dofadr[0] : j.dofadr[0] + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def tile_pose(self, i):
        b = self.data.body(f"tile_{i}")
        return np.r_[b.xpos.copy(), b.xquat.copy()]

    def outside_workspace(self):
        size = np.array(self.config["table_size"][:2]) / 2
        return [
            i
            for i in range(self.config["count"])
            if np.any(np.abs(self.tile_pose(i)[:2]) > size)
        ]

    def _camera_renderer(self, camera, width, height):
        if (
            self.renderer is None
            or self.renderer.width != width
            or self.renderer.height != height
        ):
            if self.renderer:
                self.renderer.close()
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer

    def rgb(self, camera="overhead", width=640, height=480):
        return self._camera_renderer(camera, width, height).render().copy()

    def rgbd(self, camera="overhead", width=640, height=480):
        """Aligned RGB and optical-axis depth in metres from one scene state."""
        renderer = self._camera_renderer(camera, width, height)
        color = renderer.render().copy()
        return color, self._render_depth(renderer)

    def depth(self, camera="overhead", width=640, height=480):
        """Optical-axis depth in metres, from the specified camera."""
        return self._render_depth(self._camera_renderer(camera, width, height))

    @staticmethod
    def _render_depth(renderer):
        renderer.enable_depth_rendering()
        try:
            return renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
