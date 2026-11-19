"""Apply the photographed SO-101 finish to the pinned visual meshes."""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

BODY_RGB = (48, 51, 57)
FINGER_RGB = (231, 228, 212)
PAD_RGB = (29, 32, 35)

STL_TRIANGLE = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)


@lru_cache(maxsize=2)
def finger_mesh_data(path: Path, length_axis, finger_start, pad_side, pad_profile):
    # The pinned visual assets are binary STL. Keep every source vertex and
    # assign a single palette sample to all three corners of each triangle.
    triangles = np.fromfile(path, dtype=STL_TRIANGLE, offset=84)
    vertices = triangles["vertices"]
    points, indices = np.unique(vertices.reshape(-1, 3), axis=0, return_inverse=True)
    centers = vertices.mean(axis=1)
    reach = np.sign(finger_start) * centers[:, length_axis]
    finger = reach >= abs(finger_start)
    profile_reach, profile_x = zip(*pad_profile)
    pad_inner_x = np.interp(reach, profile_reach, profile_x)
    pad = finger & (pad_side * (centers[:, 0] - pad_inner_x) >= -0.002)
    palette = np.where(pad, 2, finger.astype(int))
    return (
        points.ravel().tolist(),
        indices.ravel().tolist(),
        np.repeat(palette, 3).tolist(),
    )


def apply_robot_appearance(arm, mesh_dir: Path):
    body_rgba = [*(value / 255 for value in BODY_RGB), 1]
    for material in arm.materials:
        if material.name.startswith("sts3215_"):
            continue
        material.rgba = body_rgba
        material.specular = 0.20
        material.shininess = 0.15

    palette_colors = BODY_RGB + FINGER_RGB + PAD_RGB + PAD_RGB
    texture = arm.add_texture(
        name="finger_palette",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=4,
        height=1,
        nchannel=3,
    )
    texture.data = bytes(palette_colors)
    # Jaw-local reach and approximate inner face profiles in metres.
    for name, length_axis, finger_start, pad_side, pad_profile in (
        (
            "wrist_roll_follower_so101_v1",
            2,
            0.03968,
            1,
            ((0.03968, -0.0151), (0.105, -0.0079)),
        ),
        (
            "moving_jaw_so101_v1",
            1,
            -0.0229,
            -1,
            ((0.0229, -0.0083), (0.059, -0.0083), (0.066, -0.0103), (0.080, -0.0123)),
        ),
    ):
        mesh = arm.mesh(name)
        points, faces, tex_indices = finger_mesh_data(
            mesh_dir / mesh.file, length_axis, finger_start, pad_side, pad_profile
        )
        mesh.name = name
        mesh.file = ""
        mesh.uservert = points
        mesh.userface = faces
        mesh.usertexcoord = [0.125, 0.5, 0.375, 0.5, 0.625, 0.5]
        mesh.userfacetexcoord = tex_indices

        # The wrist bracket shares the fixed jaw's original body material.
        # Keep it charcoal by assigning a separate material to each jaw.
        material = arm.add_material(
            name=name + "_finish", specular=0.15, shininess=0.12
        )
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
        for geom in arm.geoms:
            if geom.meshname == name:
                geom.material = material.name

    pcb = arm.add_material(name="wrist_camera_board", rgba=[0.15, 0.18, 0.15, 1])
    arm.geom("wrist_camera_pcb").material = pcb.name
