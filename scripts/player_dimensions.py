"""Export the measured mount plan and fixed profile geometry without hardware."""

import csv
import json
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy.spatial.transform import Rotation

from demos.player_cameras import PLAYER_BUFFER, ROOT, PlayerCameras, ft
from scripts.d435i_table_pose import TABLE_TO_MARKER
from scripts.search_player_park import calibration, opening

out = ROOT / "outputs/player_dimensions"
ink = "#142f46"
blue = "#165fa6"
teal = "#007565"
orange = "#b44613"
gray = "#526778"
light = "#d8e3eb"


def uv(p):
    x, y, z = np.array(p) * 1000
    return np.array([275 - y, 275 + x, z])


def label(a, x, y, t, color=ink, s=10, **kw):
    a.text(x, y, t, ha="center", va="center", fontsize=s, color=color, **kw)


def dim(a, p, q, t, dy=10, dx=0):
    a.annotate(
        "",
        q,
        p,
        arrowprops=dict(arrowstyle="<->", color=gray, lw=1, shrinkA=0, shrinkB=0),
    )
    label(
        a,
        (p[0] + q[0]) / 2 + dx,
        (p[1] + q[1]) / 2 + dy,
        t,
        gray,
        10,
        rotation=90 if p[0] == q[0] else 0,
        bbox=dict(fc="white", ec="none", pad=1),
    )


def box(a, u, v, w, h, fc, ec=ink, **kw):
    a.add_patch(Rectangle((u - w / 2, v - h / 2), w, h, fc=fc, ec=ec, **kw))


def page(n, title):
    f = plt.figure(figsize=(14, 10))
    f.text(
        0.045,
        0.944,
        "MAHJONGBOT    /    FIXED CAMERA                                     SETUP GUIDE     •     ALL DIMENSIONS IN mm",
        color=teal,
        weight="bold",
        size=12,
    )
    f.text(0.045, 0.887, title, color=ink, size=27, weight="bold")
    f.text(
        0.045,
        0.028,
        "LACK   /   550 × 550      •      Saved D435i pose   /   20 Nov 2026      •      Measure from centers unless marked. Figures are not print templates.",
        size=10,
        color=gray,
    )
    f.text(0.92, 0.028, f"0{n} / 03", size=10, color=ink, weight="bold")
    return f


def notes(f, blocks):
    y = 0.818
    for title, lines in blocks:
        f.text(0.594, y, title, size=15, color=teal, weight="bold")
        y -= 0.038
        for line in lines:
            f.text(0.594, y, line, size=11.5, color=ink)
            y -= 0.028
        y -= 0.024


def axes(f, x, y):
    a = f.add_axes([0.025, 0.075, 0.54, 0.77])
    a.set(xlim=x, ylim=y, aspect="equal")
    a.axis("off")
    return a


def table(a, m):
    box(a, 275, 275, 550, 550, "#f2f6f8", lw=1.6)
    a.plot([0, 550], [275] * 2, ls=":", color=gray, lw=0.9)
    a.plot([275] * 2, [0, 550], ls=":", color=gray, lw=0.9)
    box(a, 275, 275, m, m, "#e4eaf0", gray, ls="--")


def save(f, pdf, name):
    pdf.savefig(f)
    f.savefig(out / (name + ".png"), dpi=160)
    plt.close(f)


def generate(c, symmetric=False):
    opening(c)
    assert np.allclose(c.scene.config["table_size"][:2], 0.55)
    cfg = json.loads((ROOT / "configs/stand_setup.json").read_text())
    raw = json.loads((ROOT / cfg["table_calibration"]).read_text())
    m = raw["marker_black_width_mm"]
    lens = uv(TABLE_TO_MARKER.T @ raw["camera_position_in_marker_m"])
    rotation = np.array(raw["marker_to_camera_rotation"]) @ TABLE_TO_MARKER
    d = rotation[2]
    direction = np.array([-d[1], d[0], d[2]])
    target = lens - direction * lens[2] / direction[2]
    yaw, pitch, roll = np.degrees(
        [
            np.arctan2(-d[1], d[0]),
            np.arcsin(-d[2]),
            np.arcsin(rotation[0, 2] / np.linalg.norm(d[:2])),
        ]
    )
    center = np.array([275, 275, 0])
    data = {
        "ArUco": center,
        "RGB optical center (measured)": lens,
        "Optical axis on table": target,
    }
    base = []
    pan = []
    wr = []
    for side, arm in c.models.items():
        b = uv(arm.base)
        base.append(b)
        p = uv(c.scene.data.xanchor[c.scene.model.joint(side + "_shoulder_pan").id])
        pan.append(p)
        w = uv(arm.camera(c.parks[side][:5])[1])
        wr.append(w)
        data[side + " model base"] = b
        data[side + " pan joint"] = p
        data[side + " parked wrist RGB"] = w
    sim = uv(calibration(c).world_from_camera[:3, 3])
    for name, xy in [("Flip", ft.FLIP_SPOT), ("Buffer", PLAYER_BUFFER)]:
        data[name] = uv([*xy, 0])
    for k, (name, rack) in enumerate(
        zip(["HuBot", "Right", "Far", "Left"], c.layout.racks)
    ):
        for i, r in enumerate(rack, 1):
            data[f"{name} rack {i:02}"] = uv(r[:3])
    for i, r in enumerate(c.stacks, 1):
        for layer in (1, 2):
            data[f"Wall {i:02} layer {layer}"] = uv(c.wall_pose(i - 1, layer)[:3])
    for i, row in enumerate(c.layout.robot_meld_rows, 1):
        for j, xy in enumerate(row, 1):
            data[f"Meld {i} slot {j}"] = uv([*xy, c.layout.flat_z])
    with (out / "locations.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "object,from_left_mm,from_right_mm,from_near_mm,from_far_mm,above_surface_mm,from_marker_plan_mm,from_marker_3d_mm,X_forward_mm,Y_left_mm".split(
                ","
            )
        )
        for name, p in data.items():
            u, v, z = p
            w.writerow(
                [
                    name,
                    *np.round(
                        [
                            u,
                            550 - u,
                            v,
                            550 - v,
                            z,
                            np.linalg.norm(p[:2] - center[:2]),
                            np.linalg.norm(p - center),
                            v - 275,
                            275 - u,
                        ],
                        3,
                    ),
                ]
            )
    with (out / "distances.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "from",
                "to",
                "right_mm",
                "forward_mm",
                "up_mm",
                "plan_mm",
                "straight_line_mm",
            ]
        )
        for (i, p), (j, q) in combinations(data.items(), 2):
            v = q - p
            w.writerow(
                [i, j, *np.round([*v, np.linalg.norm(v[:2]), np.linalg.norm(v)], 3)]
            )
    with PdfPages(out / "setup.pdf") as pdf:
        f = page(1, "Mark the two arm bases and the camera center")
        a = axes(f, (-75, 625), (-245, 615))
        table(a, m)
        dim(a, (0, 578), (550, 578), "550")
        dim(a, (-40, 0), (-40, 550), "550", 0, -12)
        label(a, 275, 293, "ArUco", s=11, weight="bold")
        label(a, 275, 256, "96 × 96")
        a.scatter(275, 275, s=25, color=ink)
        a.plot([lens[0]] * 2, [lens[1], 550], color=orange, ls=":", lw=1)
        a.annotate(
            "",
            target[:2],
            lens[:2],
            arrowprops=dict(arrowstyle="->", color=orange, ls="--", lw=1.5),
        )
        dim(a, (0, 405), (275, 405), "275")
        dim(a, (502, 0), (502, 275), "275", 0, 12)
        for (u, v, z), p, t in zip(base, pan, ["L", "R"]):
            a.plot([u, u], [0, p[1]], color=blue)
            a.scatter(u, v, s=146, color=blue, zorder=5)
            a.scatter(*p[:2], s=75, facecolor="white", edgecolor=blue, lw=2, zorder=4)
            label(a, u, 86, t + " arm", blue, 12, weight="bold")
            a.plot([u, u], [0, -46], color=gray, lw=0.7)
        dim(a, (0, -28), (base[0][0], -28), f"{base[0][0]:.1f}")
        dim(a, (base[0][0], -28), (base[1][0], -28), f"{base[1][0] - base[0][0]:.1f}")
        dim(a, (base[1][0], -28), (550, -28), f"{550 - base[1][0]:.1f}")
        label(a, 345, 18, "NEAR EDGE", s=10, weight="bold")
        a.plot([0, 0], [0, lens[1]], lw=0.8, color=gray)
        dim(a, (0, lens[1]), (lens[0], lens[1]), "225.4 from left", 15)
        dim(a, (348, lens[1]), (348, 0), "187.8 back", 0, 13)
        a.plot([lens[0], 348], [lens[1]] * 2, color=gray, lw=0.7)
        a.scatter(*lens[:2], s=135, color=orange, zorder=5)
        label(a, lens[0], -211, "D435i   /   HuBot side", orange, 12, weight="bold")
        notes(
            f,
            [
                (
                    "01   Stand behind HuBot",
                    [
                        "Face the far edge. Your left is the left arm side.",
                        "Use the near left corner as the tape origin.",
                        "Center the marker 275 from each edge, with its",
                        "canonical top facing the far edge.",
                    ],
                ),
                (
                    "02   Mark the arm centerlines",
                    [
                        f"Left arm     {base[0][0]:.1f} from the left edge.",
                        f"Right arm   {550 - base[1][0]:.1f} from the right edge.",
                        "Both arms face into the table. Use the stock",
                        "flange rear edge as the flush reference.",
                    ],
                ),
                (
                    "03   Check the shoulder axes",
                    [
                        "Open circles mark the rotation axes. Measure",
                        f"{pan[0][1]:.1f} inward on the left and {pan[1][1]:.1f} on the right.",
                        "Solid blue dots are model origins at depths",
                        f"{base[0][1]:.1f} and {base[1][1]:.1f}. These are not screw holes.",
                        "Simulation only. Verify the mount before use."
                        if symmetric
                        else "The right fit differs by 1.7 from a flush model.",
                        "Check calibration after any physical change.",
                    ],
                ),
                (
                    "04   Locate the RGB lens",
                    [
                        "The orange dot is the lens projected onto the",
                        "table plane. Measure 49.6 left of the midline",
                        "and 187.8 behind the edge. See page 2 for height.",
                    ],
                ),
            ],
        )
        save(f, pdf, "mounts")
        f = page(2, "Set the RGB lens height and viewing angle")
        a = axes(f, (-260, 610), (-190, 600))
        label(
            a, 140, 552, "SIDE VIEW    /    HuBot on the left", teal, 13, weight="bold"
        )
        box(a, 275, -25, 550, 50, "#e4eaf0")
        a.plot([lens[1], 0], [0, 0], ls=":", color=gray)
        a.plot([lens[1], lens[1]], [0, lens[2]], ls=":", color=gray)
        a.plot([lens[1], 385], [lens[2]] * 2, ls="--", color=gray, lw=1)
        a.plot([lens[1], target[1]], [lens[2], 0], color=orange, lw=2)
        a.scatter(lens[1], lens[2], s=120, color=orange)
        label(a, lens[1] + 34, 414, "RGB lens", orange, 12, weight="bold")
        label(a, 15, 320, f"{pitch:.1f}° down", orange, 12, weight="bold")
        dim(a, (-230, 0), (-230, lens[2]), "372.0", 0, -10)
        dim(a, (lens[1], -79), (0, -79), "187.8")
        dim(a, (0, -79), (275, -79), "275")
        dim(a, (275, -79), (550, -79), "275")
        for x, txt in [(0, "Near edge"), (275, "Marker"), (550, "Far edge")]:
            a.plot([x, x], [0, -90], color=gray, lw=0.8)
            label(a, x, -122, txt, s=11)
        a.scatter(275, 0, s=50, color=ink, zorder=4)
        a.scatter(target[1], 0, color=orange, s=40, zorder=5)
        a.annotate(
            "Optical axis hits the table",
            xy=(target[1], 4),
            xytext=(320, 135),
            color=orange,
            size=11,
            arrowprops=dict(arrowstyle="->", color=orange),
        )
        label(a, 174, 200, "Axis shown in side projection", gray, s=10)
        notes(
            f,
            [
                (
                    "01   Reproduce the saved viewpoint",
                    [
                        "Measure to the RGB optical center, not the tripod",
                        "socket or the middle of the camera housing.",
                        f"Height above the marker plane     {lens[2]:.1f}",
                        f"Lens to marker, horizontal              {np.linalg.norm(lens[:2] - center[:2]):.1f}",
                        f"Lens to marker, straight line           {np.linalg.norm(lens - center):.1f}",
                    ],
                ),
                (
                    "02   Match the rotation",
                    [
                        f"Tilt down {pitch:.1f}° from horizontal. Turn {yaw:.1f}° right",
                        "from straight ahead. The image right axis rises",
                        f"{roll:.1f}° toward the right. The axis meets the table",
                        f"{275 - target[0]:.1f} left of center and {275 - target[1]:.1f} toward HuBot.",
                        "Confirm the view with marker 0 before dealing.",
                    ],
                ),
                (
                    "03   Keep the software offset separate",
                    [
                        f"MuJoCo uses {sim[0]:.1f} from the left and {abs(sim[1]):.1f} back",
                        "using the unmodified ArUco pose. Use page 1"
                        if symmetric
                        else "after the arm alignment correction. Use page 1",
                        "for the physical lens. Leave an aligned mount in place.",
                    ],
                ),
                (
                    "04   Wrist lenses move with the arms",
                    [
                        "Parked estimates only, from left / inward / height",
                        *[
                            f"{side}     {u:.1f}   /   {v:.1f}   /   {z:.1f}"
                            for side, (u, v, z) in zip(["Left  ", "Right"], wr)
                        ],
                        "No separate table mounts are needed.",
                    ],
                ),
            ],
        )
        save(f, pdf, "camera")
        f = page(3, "Place the racks, wall stacks and handoff points")
        a = axes(f, (-45, 595), (-65, 595))
        table(a, m)
        for k, rack in enumerate(c.layout.racks):
            for i, r in enumerate(rack, 1):
                u, v, _ = uv(r[:3])
                box(
                    a,
                    u,
                    v,
                    *((22, 14) if k % 2 == 0 else (14, 22)),
                    teal if k == 0 else "#c4d6e4",
                    "white",
                    lw=0.4,
                )
                label(
                    a,
                    u,
                    v,
                    str(i),
                    "white" if k == 0 else ink,
                    7,
                    rotation=90 * (k % 2),
                )
        for i, r in enumerate(c.stacks, 1):
            u, v, _ = uv(r[:3])
            w, h = (
                abs(Rotation.from_quat(np.roll(r[3:], -1)).as_matrix())
                @ np.array([22, 30, 14])
            )[[1, 0]]
            box(a, u, v, w, h, blue, "white", lw=0.5)
            label(a, u, v, str(i), "white", 8)
        for name in ["Buffer", "Flip"]:
            u, v, _ = data[name]
            a.scatter(u, v, s=80, color=orange, zorder=5)
            label(a, u, v - 23, name, orange, 10, weight="bold")
        for b in base:
            a.scatter(*b[:2], s=100, color=blue)
        label(a, 275, 24, "HuBot", teal, 13, weight="bold")
        dim(a, (0, -28), (550, -28), "550")
        dim(a, (-23, 0), (-23, 171), "171", 0, -10)
        label(a, 275, 575, "FAR PLAYER", gray, s=11, weight="bold")
        notes(
            f,
            [
                (
                    "01   Rack centers",
                    [
                        "HuBot’s row is 171 inward from the near edge.",
                        "Slot 1 is 459 from the left. Slot 17 is 91 from",
                        "the left. Use 23 center spacing and a 1 gap.",
                        "The other rows sit 25 from their own edges.",
                        "Side slots span 167.5 to 535.5 from the near edge."
                        if symmetric
                        else "Numbers indicate slots, including the draw slot.",
                    ],
                ),
                (
                    "02   Wall centers in blue",
                    [
                        "Read each pair as distance from left / inward.",
                        "First stack in each run, then step 23 as shown.",
                        "01     410 / 240       first pickup stack",
                        "02     356 / 300       left through 09",
                        "10     462 / 315       forward through 15",
                        "16     390 / 445       left through 25",
                        "26       88 / 360       back through 31",
                        f"32     367 / {data['Wall 32 layer 1'][1]:.0f}       left through 40",
                    ],
                ),
                (
                    "03   Transfer points in orange",
                    [
                        "Flip center          65 / 193       Buffer     315 / 207",
                        "Tile size     22 × 30 × 14. Two flat tiles stack to 28.",
                        "These points mark tile centers, not hardware.",
                    ],
                ),
                (
                    "04   Check the marker first",
                    [
                        "Some wall stacks cover the dashed marker area.",
                        "Verify alignment on an empty table before play.",
                    ],
                ),
            ],
        )
        save(f, pdf, "playfield")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--symmetric",
        action="store_true",
        default=True,
        help="Export the default 90 mm layout.",
    )
    profiles.add_argument(
        "--fixed-camera",
        dest="symmetric",
        action="store_false",
        help="Export the older fitted layout.",
    )
    args = parser.parse_args()
    if args.symmetric:
        out = ROOT / "outputs/symmetric"
    out.mkdir(parents=True, exist_ok=True)
    camera = PlayerCameras(profile="symmetric" if args.symmetric else "fixed")
    try:
        generate(camera, args.symmetric)
    finally:
        camera.scene.close()
