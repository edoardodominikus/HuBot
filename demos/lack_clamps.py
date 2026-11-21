"""Schematic screw clamps for the stock flange resting on the LACK."""

import numpy as np


def measure_base_alignment(model, data, side):
    """Measure the stock flange and the separate hardware above it."""
    table = model.geom("table")
    table_center = data.geom_xpos[table.id]
    edge = table_center[0] - table.size[0]
    tabletop = table_center[2] + table.size[2]
    base = model.body(side + "_base")
    start = base.geomadr.item()
    vertices = {}
    for geom_id in range(start, start + base.geomnum.item()):
        mesh = model.mesh(model.geom_dataid[geom_id])
        first = mesh.vertadr.item()
        local = model.mesh_vert[first : first + mesh.vertnum.item()]
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        vertices[mesh.name.removeprefix(side + "_")] = (
            local @ rotation.T + data.geom_xpos[geom_id]
        )

    flange = vertices["base_so101_v2"]
    return {
        "flange_rear_offset_m": float(flange[:, 0].min() - edge),
        "flange_bottom_offset_m": float(flange[:, 2].min() - tabletop),
        "flange_inside_tabletop": bool(
            np.all(np.abs(flange[:, :2] - table_center[:2]) <= table.size[:2] + 1e-6)
        ),
        "controller_bracket_overhang_m": float(
            max(0, edge - vertices["waveshare_mounting_plate_so101_v2"][:, 0].min())
        ),
        "motor_holder_overhang_m": float(
            max(0, edge - vertices["base_motor_holder_so101_v1"][:, 0].min())
        ),
    }


def configure_direct_clamps(cfg):
    """Align the rear face of the stock mounting flange with the player edge."""
    edge = -cfg["table_size"][0] / 2
    underside = -cfg["table_size"][2]
    orange = [0.88, 0.32, 0.07, 1]
    steel = [0.57, 0.62, 0.65, 1]
    geoms = []

    for side, mount in cfg["robot"]["mounts"].items():
        base_y = mount[1]
        # Rear of base_so101_v2 relative to the pinned model origin.
        mount[0] = edge + 0.022365
        # The lowest vertex of the pinned base flange is 2.4 mm below baseframe.
        mount[2] = 0.0024
        prefix = f"{side}_clamp_"

        def tube(name, p, q, radius, rgba, kind="cylinder"):
            geoms.append(
                dict(
                    name=prefix + name,
                    type=kind,
                    fromto=[*p, *q],
                    size=[radius],
                    rgba=rgba,
                )
            )

        # Approximate contact over the outer side of the stock flange.
        y = base_y + np.copysign(0.039, base_y)
        back, screw = edge - 0.016, mount[0] + 0.010
        lower = underside - 0.073
        top = 0.0024 + 0.0151 + 0.008
        outline = [
            (screw, y, top),
            (back + 0.013, y, top),
            (back, y, top - 0.016),
            (back, y, lower + 0.016),
            (back + 0.013, y, lower),
            (screw, y, lower),
        ]
        for i, (p, q) in enumerate(zip(outline, outline[1:])):
            tube(f"frame_{i}", p, q, 0.008, orange, "capsule")
        tube(
            "screw_boss",
            [screw, y, lower - 0.009],
            [screw, y, lower + 0.009],
            0.012,
            orange,
        )
        tube(
            "spindle",
            [screw, y, lower - 0.025],
            [screw, y, underside - 0.004],
            0.005,
            steel,
        )
        tube(
            "swivel_pad",
            [screw, y, underside - 0.004],
            [screw, y, underside],
            0.011,
            steel,
        )
        tube(
            "t_handle",
            [screw, y - 0.033, lower - 0.023],
            [screw, y + 0.033, lower - 0.023],
            0.003,
            steel,
            "capsule",
        )

    cfg["mount_preview"] = []
    cfg.setdefault("sensor_rig_preview", []).extend(geoms)
