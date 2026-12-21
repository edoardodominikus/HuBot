"""Render the full-size connected wall print (HUBOT_CONNECTED_A4.pdf content: board(public=True, template=True))
to a PNG for the simulator texture. Needs cairo: run with /usr/bin/python3 -m scripts.render_connected_sheet OUT.png [px_per_mm].

The drawing code is taken from scripts/draw_connected_wall.py without running that script's PDF output.
Image column = mm from the left edge, image row = 550 - mm from the HuBot edge (as in the print).
"""

import sys
from pathlib import Path

import cairo

SRC = Path(__file__).with_name("draw_connected_wall.py").read_text()
body = SRC.split("mm = 72 / 25.4")[0]
body = body.replace("slide = parser.parse_args().slide", "slide = TABLE_SHEET == 'slide'")
body = body.replace("if slide:\n    write_marks(", "if False:\n    write_marks(")   # a texture render writes no CSV


def main():
    out = Path(sys.argv[1])
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    n = int(round(550 * s))
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, n, n)
    from scripts.connected_wall import TABLE_SHEET
    g = {"__name__": "sheet", "TABLE_SHEET": TABLE_SHEET}
    exec(compile(body, "draw_connected_wall.py", "exec"), g)
    c = cairo.Context(surface)
    g["c"] = c
    c.set_source_rgb(1, 1, 1)
    c.paint()
    c.scale(s, s)
    g["board"](True, True)
    surface.write_to_png(str(out))
    print(out)


if __name__ == "__main__":
    main()
