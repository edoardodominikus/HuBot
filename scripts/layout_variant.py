"""Optional layout variant for trying a changed sheet in simulation before anything is reprinted (2026-12-15).

Unset (the default), nothing changes: the printed HUBOT_CONNECTED_WALL sheet, HUBOT_MARKS.csv and
discard_layout.positions() are used as they are. With HUBOT_LAYOUT_VARIANT=<file.json>, cells named in the
file move to new centres (mm from the left and HuBot edges, as in HUBOT_MARKS.csv):

  {"name": "v2", "move": {"B": [287, 205], "DH14": [315, 207]}}

Every reader of the layout goes through connected_wall.marks() and discard_layout.positions(), which apply
this, so the website click, layout_register and the simulator all see the same variant. Size is unchanged.
"""

import json
import os
from pathlib import Path

ENV = "HUBOT_LAYOUT_VARIANT"


def load():
    p = os.environ.get(ENV)
    if not p:
        return None
    v = json.loads(Path(p).read_text())
    v.setdefault("name", Path(p).stem)
    return v


def name():
    v = load()
    return None if v is None else v["name"]


def apply(rows):
    """rows: (id, from_left, from_hubot, width, depth, ...) -> the same with moved centres."""
    v = load()
    move = {} if v is None else v.get("move", {})
    for r in rows:
        if r[0] in move:
            fl, fh = move[r[0]]
            r = (r[0], float(fl), float(fh), *r[3:])
        yield r
