"""Render the connected wall guide with /usr/bin/python3 -m scripts.draw_connected_wall."""

import argparse
import math

import cairo

from scripts.connected_wall import (
    ROOT,
    check,
    exposed,
    marks,
    positions,
    proposed_rows,
    write_marks,
)

parser = argparse.ArgumentParser()
parser.add_argument("--slide", action="store_true")
slide = parser.parse_args().slide
public_rows = proposed_rows if slide else exposed
check(public_rows)
if slide:
    write_marks(ROOT / "HUBOT_SLIDE_MARKS.csv", proposed_rows)
rows = [(k, x, 550 - y, w, h) for k, x, y, w, h in marks(public_rows)]
ink = "13324a"
g = "006353"
b = "165ba0"
v = "704194"
a = "ac4314"


def color(h):
    c.set_source_rgb(*[i / 255 for i in bytes.fromhex(h)])


def line(x, y, u, t, col=ink, stroke_width=1):
    color(col)
    c.set_line_width(stroke_width)
    c.move_to(x, y)
    c.line_to(u, t)
    c.stroke()


def txt(x, y, text, size=10, col=ink, bold=True, left=False):
    c.select_font_face("DejaVu Sans", 0, int(bold))
    c.set_font_size(size)
    color(col)
    c.move_to(x if left else x - c.text_extents(text)[4] / 2, y)
    c.show_text(text)


def rect(x, y, w, h, col, fill, stroke_width=0.7):
    c.rectangle(x, y, w, h)
    color(fill)
    c.fill_preserve()
    color(col)
    c.set_line_width(stroke_width)
    c.stroke()


def ext(x, y, u, t, col):
    c.set_dash([3, 2])
    line(x, y, u, t, col, 0.65)
    c.set_dash([])


def arrow(x, y, u, t, col):
    line(x, y, u, t, col, 1)
    for i, j, k, m in [(x, y, u, t), (u, t, x, y)]:
        ang = math.atan2(m - j, k - i)
        for d in (-0.48, 0.48):
            line(i, j, i + 5 * math.cos(ang + d), j + 5 * math.sin(ang + d), col, 1.2)


def board(public=False, template=False):
    if not template:
        txt(
            0,
            -65,
            (
                "HuBot    /    Slide trial"
                if slide
                else "HuBot    /    "
                + ("Public tiles" if public else "Connected draw wall")
            ),
            21,
            ink,
            True,
            True,
        )
        txt(503, -65, "55 × 55 cm", 15)
        txt(
            0,
            -44,
            "View from behind HuBot. All distances are in cm to tile centers. Use removable marks.",
            11,
            ink,
            False,
            True,
        )
        txt(275, -13, "FAR EDGE", 10)
    rect(0, 0, 550, 550, ink, "ffffff", 1.4)
    rect(227, 227, 96, 96, a, "fff4e8")
    txt(275, 287, " ", 11, a)
    txt(275, 302, " ", 9, a, False)
    for k, x, y, w, h in rows:
        co, fill = (
            ("903356", "ffdae7")
            if k.startswith("FL")
            else (("684590", "ebe2ff") if k[1] in "135" else ("855114", "ffe8c0"))
            if k.startswith("M")
            else (b, "e3f0ff")
            if k[0] == "W"
            else (v, "efe6f8")
            if len(k) == 1
            else (g, "e0f4ed")
        )
        if k.startswith("M") and k.endswith("4"):
            c.set_dash([2, 1])
        if k.endswith("17") and co == g:
            c.set_dash([2, 1])
            fill = "ffffff"
        rect(x - w / 2, y - h / 2, w, h, co, fill)
        c.set_dash([])
        c.save()
        c.translate(x, y)
        if w < h and len(k) > 1 and not k.startswith(("FL", "M")):
            c.rotate(-math.pi / 2)
        txt(
            0,
            -2.4 if template else 2.2,
            k,
            4 if template else 6.7 if len(k) > 1 else 10,
            co,
        )
        c.restore()
    colors = {
        "H": ("863400", "ffcc93"),
        "F": ("55318b", "e1d3fa"),
        "L": ("07534e", "9ae2d3"),
        "R": ("822242", "ffbfd2"),
        "X": ("334457", "dce2e6"),
    }
    if public:
        for code, x, y, w, h in positions():
            co, fill = colors[code[1]]
            rect(x - w / 2, 550 - y - h / 2, w, h, co, fill)
            txt(x, 550 - y + (-3 if template else 2.5), code, 5 if template else 7, co)
    else:
        txt(275, 270, "ArUco", 14, a)
        txt(275, 290, "9.6 × 9.6", 11, a)
        txt(275, 310, "Leave clear", 10, a)
        for x, y, u, t in [
            (0, 407, 90, 407),
            (460, 407, 550, 407),
            (65, 0, 65, 60),
            (495, 328, 495, 550),
        ]:
            arrow(x, y, u, t, b)
        for x, y, t in [
            (45, 421, "9"),
            (505, 421, "9"),
            (54, 34, "6"),
            (480, 461, "22.2"),
        ]:
            txt(x, y, t, 11, b)
        for x, y, u, t in [
            (425, 275, 425, 122),
            (389, 90, 161, 90),
            (125, 122, 125, 275),
        ]:
            line(x, y, u, t, b, 2)
            ang = math.atan2(y - t, x - u)
            for d in (-0.48, 0.48):
                line(u, t, u + 9 * math.cos(ang + d), t + 9 * math.sin(ang + d), b, 2)
        txt(275, 120, "16 stacks across", 15, b)
        txt(275, 154, "40 stacks   /   80 tiles", 18)
        txt(275, 176, "Two face down tiles per stack", 12, ink, False)
        txt(275, 196, "2.2 cm pitch, touching edges", 12, ink, False)
        for x in (168, 382):
            txt(x, 223, "12 stacks", 12, b)
        txt(159, 331, "TAIL  /  REPLACE", 10, b)
        txt(410, 331, "START", 11, b)
    if template:
        for k, x, y, w, h in rows + [
            (k, x, 550 - y, w, h) for k, x, y, w, h in positions()
        ]:
            line(x - 2, y, x + 2, y, ink, 0.35)
            line(x, y - 2, x, y + 2, ink, 0.35)
        return
    for x in (90, 460):
        line(x, 531, x, 550, g, 2)
        txt(x, 524, "Shoulder", 10, g)
    if slide:
        for y, label in [
            (407, "M1, M2    14.3"),
            (440, "M3, M4    11.0"),
            (473, "Flowers    7.7"),
            (506, "M5    4.4"),
        ]:
            txt(401, y + 3, label, 10, v)
        txt(275, 540, "Keep the right end of each row clear", 10, a)
    else:
        txt(275, 397, "HuBot rack   /   17.1", 9, g)
        txt(164, 460, "9.3", 10, v)
        txt(386, 460, "9.3", 10, v)
        txt(275, 536, "Flowers   /   5.2 from HuBot", 11, "903356")
    if public:
        notes = [
            "Discards    /    DH HuBot    DL Left    DF Far    DR Right    DX Shared overflow",
            "Left and right columns sit 12.2 and 15.5 from their respective side edges.",
            "Far rows sit 34 and 37.5 from HuBot. Shared overflow sits 41 from HuBot.",
            "HuBot rows sit 24.6 and 20.5 from HuBot. Follow the labels around B.",
            "Keep the marker free of tape. DH03 through DH06 cover it during play.",
            "Only 0.2 cm separates some side discards from the wall. Test with real tiles.",
            "Use spaces 01 to 16 per player, then DX01 to DX08. FL and M belong to HuBot.",
        ]
    else:
        txt(196, 351, "B   Transfer      T   Flip", 10, v)
        txt(
            275,
            367,
            "Side racks   3 from each side     /     Far rack   2.5 from far",
            10,
            g,
        )
        notes = [
            "Wall centers in cm    /    Begin at W01 and follow the arrows",
            "W01 to W12     9 from right. Start 22.2 from HuBot and finish at 46.4.",
            "W13 to W28     6 from far edge. Start 11 from right and finish 11 from left.",
            "W29 to W40     9 from left. Start 46.4 from HuBot and finish at 22.2.",
            "Lay tiles with the short edge along the row. Both turns have 0.6 cm of contact.",
            "Draw from W01. Take replacements from the remaining tail, starting at W40.",
            "Test layout only. Direct robot pickup from touching stacks remains blocked.",
        ]
    txt(275, 572, "HUBOT EDGE", 11)
    for i, t in enumerate(notes):
        txt(0, 600 + i * 21, t, 11, ink if i < 5 else a, i == 0, True)


mm = 72 / 25.4


def pdf(name):
    global s, c
    s = cairo.PDFSurface(name + ".pdf", 210 * mm, 297 * mm)
    c = cairo.Context(s)


pdf("HUBOT_SLIDE_LAYOUT" if slide else "HUBOT_CONNECTED_WALL")
c.scale(210 * mm / 620, 210 * mm / 620)
c.translate(35, 99)
for public in (False, True):
    board(public)
    c.show_page()
txt(0, -57, "HuBot    /    Flowers and melds", 21, ink, True, True)
txt(
    0,
    -31,
    "All centers in cm. Measure from the left edge and from HuBot’s edge.",
    11,
    ink,
    False,
    True,
)
c.save()
c.rectangle(0, 0, 550, 187)
c.clip()
c.translate(-57 if slide else -137.5, -592)
c.scale(1.5, 1.5)
board(True, True)
c.restore()
measurements = [["Use", "From HuBot", "Centers from the left edge"]]
for group in ("M1", "M2", "M3", "M4", "M5", "FL"):
    cells = [cell for cell in public_rows() if cell[0].startswith(group)]
    measurements.append(
        [
            group if group != "FL" else "FL1 to FL8",
            str(cells[0][2] / 10),
            "     ".join(str(p[1] / 10) for p in cells),
        ]
    )
for i, columns in enumerate(measurements):
    y = 212 + i * 29
    line(0, y + 8, 550, y + 8, "c9d8de", 0.7)
    for x, t in zip((0, 87, 190), columns):
        txt(x, y, t, 10 if i == 6 else 11, ink, i == 0 or x == 0, True)
for i, t in enumerate(
    [
        "How to use the spaces",
        "Lay tiles face up with the 3 cm side pointing toward the far edge.",
        "M21 means group 2, tile 1. Fill three spaces for Chi or Pong. Use all four for Kong.",
        "Expose flowers in order from FL1 to FL8. The number describes the space, not the face.",
        "Trial only. Select --slide-layout in the camera advisor. Keep all marks temporary."
        if slide
        else "Complete opening replacements before starting the advisor with 16 regular tiles.",
        "Fill from left to right. Never slide past a later occupied space."
        if slide
        else "During a HuBot draw, expose one flower and confirm it before taking a replacement.",
        "Use the last occupied stack at the tail. Move from W40 toward W01 as stacks empty.",
        "If another flower appears, repeat. Check remaining draws and special wins first.",
        "These spaces belong to HuBot. Opponent displays need separate room.",
        "Check camera visibility and arm clearance with temporary marks before use.",
    ]
):
    txt(0, 445 + i * 29, t, 14 if not i else 11, ink if i < 8 else a, not i, True)
c.show_page()
s.finish()
pdf("HUBOT_SLIDE_A4" if slide else "HUBOT_CONNECTED_A4")
c.scale(mm, mm)
for i in range(3):
    for j in range(3):
        x, y = 180 * j, 180 * i
        txt(
            10,
            17,
            (
                "HuBot    /    Slide trial    /    "
                if slide
                else "HuBot    /    Connected wall    /    "
            )
            + "ABC"[i]
            + str(j + 1),
            6,
            ink,
            True,
            True,
        )
        txt(
            10,
            26,
            "A is the far row. C is the HuBot row. Columns 1, 2, 3 run left to right.",
            3.6,
            ink,
            False,
            True,
        )
        txt(
            10,
            34,
            f"Left edge range  {x} to {x + 190} mm       •       HuBot edge range  {360 - y} to {550 - y} mm",
            3.5,
            ink,
            False,
            True,
        )
        c.save()
        c.rectangle(10, 44, 190, 190)
        c.clip()
        c.translate(10 - x, 44 - y)
        board(True, True)
        for u in (185, 365):
            for t in (185, 365):
                line(u - 3, t, u + 3, t, a, 0.4)
                line(u, t - 3, u, t + 3, a, 0.4)
        c.restore()
        c.rectangle(10, 44, 190, 190)
        color(ink)
        c.set_line_width(0.15)
        c.stroke()
        txt(
            10,
            245,
            "Print at 100% actual size. Trim on the frame. Overlap sheets by 10 mm.",
            3.5,
            ink,
            False,
            True,
        )
        txt(
            10,
            253,
            "Align orange crosses. Transfer center marks only. Leave the marker untouched.",
            3.5,
            ink,
            False,
            True,
        )
        line(10, 269, 110, 269, ink, 0.2)
        line(10, 267, 10, 271, ink, 0.2)
        line(110, 267, 110, 271, ink, 0.2)
        txt(60, 277, "100 mm", 3.6)
        txt(150, 270, "Frame height 190 mm", 3.6)
        c.show_page()
s.finish()
