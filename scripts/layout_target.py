"""Pick targets from the ArUco-calibrated overhead camera and the printed layout.

Decided with the user on 2026-12-14: rely on the marker pose and the known tile
coordinates, not on D435i heights. The D435i reads tile tops about 3 mm low on this
table (14 mm tiles read 10.6 to 11.6 mm), which made the 10 to 18 mm layer window fail.

A click in the RGB image is cast onto the known top face height (14 mm single or bottom
tile, 28 mm top of a stack, chosen by the operator) and snapped to the nearest wall slot
(W01 to W40). Wall tiles touch their neighbours along the long sides, so they are always
gripped across their 30 mm length (end grip). A click away from the wall is a free tile:
its centre and angle come from the RGB edges at 14 mm, and the wrist camera refines them.

Depth only answers coarse questions where its 3 mm error does not matter:
empty (about 0), one tile (about 14) or a stack (about 28).

2026-12-16: the old depth check read the pixel where the chosen layer's top WOULD be. In this oblique view a
28 mm top is seen about 20 mm further along the wall than a 14 mm top, so "W04 top of stack" on a single W04
measured the side of the W05 stack (22.7 mm) and was accepted. Wall slots now ask scripts/stack_height
(camera re-aligned to the print, depth points taken by their own 3D position inside the slot, checked
against the RGB picture). The old depth check is only used when that answer is unsure, and says so.
"""

import numpy as np

from scripts import overhead_perception, stack_height
from scripts.connected_wall import stacks

TILE_MM = 14.0
LAYERS = {"lower": TILE_MM, "upper": 2 * TILE_MM}
SNAP_MM = 11.0           # half the 22 mm wall pitch: a click always names one slot
EMPTY_BELOW_MM = 5.0     # depth below this: nothing there
STACK_ABOVE_MM = 21.0    # depth above this: two tiles (midway between 14 and 28)


def table_xy(from_left, from_hubot):
    return np.array([from_hubot - 275.0, 275.0 - from_left])


def wall_slots():
    """{id: (xy mm, long axis yaw deg)} for W01 to W40."""
    out = {}
    for k, from_left, from_hubot, width, depth in stacks():
        out[k] = (table_xy(from_left, from_hubot), 90.0 if width > depth else 0.0)
    return out


WALL = wall_slots()


def snap_wall(xy):
    """(slot, xy, yaw) of the wall slot under xy, or None."""
    k, (c, yaw) = min(WALL.items(), key=lambda kv: np.linalg.norm(kv[1][0] - xy))
    if np.linalg.norm(c - xy) > SNAP_MM:
        return None
    return k, c, yaw


def ray_wall_hit(check, pin, top, height_of=None):
    """First wall slot whose block (footprint 30 x 22 mm, 0 to top mm high) the camera ray through
    pin meets, searching from the top down. A click on the visible side of a stack counts.
    The ray only gets further from the camera as z drops, so the first hit is the nearest block.

    height_of(slot) -> 0, 1, 2 or None: where the stack height is known the block is that tall
    (14 mm a tile), so a click on a tile's visible top names that tile whatever layer is selected.
    In this oblique view 14 mm of height moves the ray about one slot along the wall (2026-12-16)."""
    known = {}

    def tall(k):
        if height_of is None:
            return top
        if k not in known:
            n = height_of(k)
            known[k] = top if n is None else 14.0 * n
        return known[k]

    start = top if height_of is None else max(top, *LAYERS.values())
    zs = np.arange(start, -0.01, -0.5)
    xy = np.asarray(check.s.plane([list(pin)] * len(zs), zs[:, None]), float)[:, :2]
    for z, p in zip(zs, xy):
        for k, (c, yaw) in WALL.items():
            a = np.deg2rad(yaw)
            d = p - c
            if (abs(d @ [np.cos(a), np.sin(a)]) <= 15.5
                    and abs(d @ [-np.sin(a), np.cos(a)]) <= 11.5
                    and z <= tall(k) + 1e-6):
                return k, c, yaw
    return None


def rgb_face(check, image, xy, z):
    """Centre (mm) and long axis yaw of the tile face around xy at height z, from RGB edges only."""
    import cv2

    from scripts.pin_target import back_edges

    v, u = np.mgrid[-80:81, -80:81]
    coords = np.stack([xy[0] - v / 2, xy[1] - u / 2, np.full_like(v, z, dtype=float)], axis=-1)
    uv = check.s.project(coords.reshape(-1, 3)).reshape(*u.shape, 2)
    patch = cv2.remap(image, uv.astype("f"), None, cv2.INTER_LINEAR)
    delta, yaw, _ = back_edges(patch)
    return np.asarray(xy, float) + delta, float(yaw)


def depth_height(check, depth, xy, z):
    """Median depth height (mm) over the face centre, or None without enough samples."""
    cam = np.array([xy[0], xy[1], z]) @ check.s.R.T + check.s.t
    p = cam @ check.s.K.T
    pts = check.points(depth, [int(round(p[0] / p[2])), int(round(p[1] / p[2]))], radius=6)
    if len(pts) < 15:
        return None
    return float(np.median(pts[:, 2]))


def layer_interlock(layer, height):
    """Refusal for a gross disagreement between the chosen layer and depth, else ""."""
    if height is None:
        return ""
    if height < EMPTY_BELOW_MM:
        return f"Nothing there: depth reads {height:.0f} mm (a tile reads about 11)"
    if layer == "upper" and height < STACK_ABOVE_MM:
        return (f"No top tile here: depth reads {height:.0f} mm, a two tile stack reads about 25. "
                "Choose Single or bottom")
    if layer == "lower" and height >= STACK_ABOVE_MM:
        return (f"This is a full stack (depth {height:.0f} mm). Take the top tile first: "
                "choose Top of stack")
    return ""


class LayerRefusal(ValueError):
    """The chosen layer is not on this wall slot. Carries what is there, so the page can switch to it."""

    def __init__(self, why, slot, top_layer, top_pixel):
        super().__init__(why)
        self.slot, self.top_layer, self.top_pixel = slot, top_layer, top_pixel


def stack_state(check, image, depth, slot):
    """scripts/stack_height row for a wall slot, or None without an RGB frame or a real camera survey."""
    if image is None or slot is None or not hasattr(check, "R") or not hasattr(check.s, "project"):
        return None
    try:
        return overhead_perception.estimate(check, image, depth).get(slot)
    except Exception as exc:  # noqa: BLE001  never worse than the old check
        return dict(height=None, top_layer=None, confidence=0.0, depth_mm=None, offset_mm=None,
                    reason=f"{slot} unsure: stack height failed ({type(exc).__name__}: {exc})")


def slot_pixel(check, slot, layer):
    """RGB pixel of a wall slot's top face at the layer's height (what a slot button sends)."""
    xy, _ = WALL[slot]
    return check.s.project([[*xy, LAYERS[layer]]])[0].round().astype(int).tolist()


def slot_interlock(check, depth, slot, layer, state):
    """(refusal or "", depth reading or None, note). Uses the stack height answer when it is sure, else the old
    depth check at the slot, and says so."""
    if state is not None and state.get("conflict"):   # 2026-12-16: sources disagree, never fall back to one of them
        return (f"{state['reason']}. Not picked: straighten the tiles there or take the neighbour first",
                state.get("depth_mm"), state["reason"])
    if state is not None and state.get("height") is not None:
        return stack_height.layer_refusal(slot, layer, state), state.get("depth_mm"), state["reason"]
    height = None if depth is None else depth_height(check, depth, WALL[slot][0], LAYERS[layer])
    note = "old depth check" if state is None else f"{state['reason']}. Old depth check used"
    return layer_interlock(layer, height), height, note


def locate(check, image, depth, pin, layer, slot=None):
    """Target for grasp_tile from one RGB click. Raises ValueError with a plain reason.

    slot: a wall slot named by a slot button. It is taken as is, so a slot hidden behind a taller
    neighbour is still that slot (its centre pixel shows the neighbour's top)."""
    if layer not in LAYERS:
        raise ValueError("Layer must be upper or lower")
    z = LAYERS[layer]
    xy = np.asarray(check.s.plane([list(pin)], z)[0][:2], float)
    if slot is not None and slot not in WALL:
        raise ValueError(f"Unknown wall slot {slot}")
    snapped = ((slot, *WALL[slot]) if slot is not None else
               ray_wall_hit(check, pin, z, lambda k: (stack_state(check, image, depth, k) or {}).get("height"))
               or snap_wall(xy))
    if snapped:
        slot, centre, yaw = snapped
        kind, grip, match = "wall", 30.0, dict(across_mm=8.0, along_mm=15.0)
    else:
        if layer == "upper":
            raise ValueError("Top of stack is only for wall slots. Click a wall stack or choose Single or bottom")
        slot, kind, grip, match = None, "free", None, dict(across_mm=20.0, along_mm=20.0)
        try:
            centre, yaw = rgb_face(check, image, xy, z)
            edges = "RGB edges"
        except ValueError:
            from scripts.tile_back_fit import fit_back
            t = fit_back(image, check.s.project, xy) if layer == "lower" and image is not None else None
            if t is not None:          # 2026-12-17: a reflection or the green side hides an edge, the shape is clear
                centre, yaw, edges = np.array([t["x_mm"], t["y_mm"]]), t["yaw_deg"], "shape of the green back"
            else:
                centre, yaw, edges = xy, None, "click point (no clear tile edges, the wrist camera decides)"
    state, note = None, None
    if snapped:
        state = stack_state(check, image, depth, slot)
        why, height, note = slot_interlock(check, depth, slot, layer, state)
        if why:
            top = None if state is None else state.get("top_layer")
            raise LayerRefusal(why, slot, top, None if top is None else slot_pixel(check, slot, top))
    else:
        height = None if depth is None else depth_height(check, depth, centre, z)
        why = layer_interlock(layer, height)
        if why:
            raise ValueError(why)
    centre = np.asarray(centre, float)
    return dict(
        target_id=f"{slot or 'free'}/{layer}/{int(pin[0])}/{int(pin[1])}",
        pose=check.s.version if hasattr(check.s, "version") else None,
        pin=[int(pin[0]), int(pin[1])],
        geometry=dict(center_mm=[round(float(centre[0]), 1), round(float(centre[1]), 1), z],
                      yaw_deg=None if yaw is None else float(yaw)),
        layout=dict(kind=kind, slot=slot, layer=layer, grip_mm=grip, match=match,
                    source="layout slot" if snapped else edges,
                    depth_mm=None if height is None else round(height, 1),
                    top_layer=None if state is None else state.get("top_layer"),
                    stack=None if state is None else {k: state.get(k) for k in
                                                      ("height", "confidence", "reason", "offset_mm", "depth_mm")},
                    stack_note=note),
    )
