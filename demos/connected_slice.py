"""Vertical slice on the simulated connected wall table (2026-12-15): one wall tile to B with the real code.

Path, as on the website: a click on the overhead image -> layout_target.locate (printed layout + ArUco
survey) -> grasp_tile.Grasp (hover, fit_tile_wrist + layout_register slot check, align, descend, grip,
carry_and_place) talking to the simulated arm server. Simulator truth is used only for the score.

  MUJOCO_GL=egl python -m demos.connected_slice --arm right --slot W01 --layer upper --dest B [--error-mm -11 0 0]
"""

import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import connected_sim as cs

FLOWERS = [f"{i}f" for i in range(1, 9)]
SUITS = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + [f"{n}z" for n in range(1, 8)]
FACING = {"H": 180.0, "F": 0.0, "R": -90.0, "L": 90.0}   # direction each rack's faces look (toward the owner)


def post_deal(seed=0, hand=tuple(f"H{i:02}" for i in range(1, 17))):
    """144 tiles: wall W01..W40 two face down layers, HuBot and the three opponents standing in their racks."""
    ids = SUITS * 4 + FLOWERS
    random.Random(seed).shuffle(ids)
    ids = iter(ids)
    tiles = []
    wall_n = min(80, len(SUITS * 4 + FLOWERS) - len(hand) - 48)   # a 17 tile hu hand (2026-12-16) leaves the wall one tile short
    for i in range(1, 41):
        k = f"W{i:02}"
        c = cs.CELLS[k]
        yaw = 90.0 if c["width"] > c["depth"] else 0.0
        for layer, z in (("l", 7.0), ("u", 21.0)):
            if 2 * (i - 1) + (layer == "u") >= wall_n:
                continue
            tiles.append(dict(name=k + layer, identity=next(ids), xy=c["xy"], z=z, pose="down", yaw=yaw))
    for k in hand:
        tiles.append(dict(name=k, identity=next(ids), xy=cs.CELLS[k]["xy"], pose="stand", facing=FACING["H"]))
    for r in "RFL":
        for i in range(1, 17):
            k = f"{r}{i:02}"
            tiles.append(dict(name=k, identity=next(ids), xy=cs.CELLS[k]["xy"], pose="stand", facing=FACING[r]))
    return tiles


def click_target(sim, slot, layer):
    """What the website does for a click on the slot in the overhead image."""
    from scripts.layout_target import LAYERS, locate

    z = LAYERS[layer]
    pin = sim.overhead_survey.project([[*cs.CELLS[slot]["xy"], z]]).reshape(2)
    check = SimpleNamespace(s=sim.overhead_survey)
    return locate(check, sim.render("overhead"), None, (int(round(pin[0])), int(round(pin[1]))), layer)


def run_pick(sim, arm, row, place_mm, *, dry=False, keys=("c", "h", "r", "r"), place_yaw_deg=None, release_extra_mm=None):
    """Run grasp_tile.Grasp exactly as web_motion starts it (auto, layout target), on the simulator."""
    cs.set_active(sim)            # hardware guard before the real motion code is used
    import scripts.grasp_tile as gt

    model = sim.belief[arm]
    args = SimpleNamespace(dry_run=dry, grasp=not dry, open_raw={"left": 2500, "right": 2300}[arm],
                           tile_width=gt.TILE_SHORT_MM, grip_torque=15.0, grip_squeeze=15, auto=True,
                           selected=row, arm=arm, place_mm=None if place_mm is None else list(place_mm),
                           place_yaw_deg=place_yaw_deg, release_extra_mm=release_extra_mm)
    feeds = (cs.SimFeed(sim, "overhead"), cs.SimFeed(sim, arm))
    job = gt.Grasp(args, model, None, feeds)
    for k in keys:
        job.keys.put(k)
    t0 = time.time()
    job.run()
    statuses = [e["status"] for e in job.events if "status" in e]
    return job, dict(run=str(job.out), statuses=statuses, wall_s=round(time.time() - t0, 1),
                     robot_s=round(sim.clock, 1), stopped=next((s for s in statuses if s.startswith("STOPPED")), None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="right")
    ap.add_argument("--slot", default="W01")
    ap.add_argument("--layer", default="upper")
    ap.add_argument("--dest", default="B")
    ap.add_argument("--error-mm", type=float, nargs=3, default=None, help="TRUE base minus believed base, mm")
    ap.add_argument("--error-deg", type=float, nargs=3, default=None, help="extra TRUE camera mount turn, deg")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=cs.OUT / "slice")
    a = ap.parse_args()
    err = None
    if a.error_mm or a.error_deg:
        err = {a.arm: dict(base_mm=a.error_mm or [0, 0, 0], mount_deg=a.error_deg)}
    tag = f"{a.arm}_{a.slot}{a.layer[0]}_to_{a.dest}" + ("_err" if err else "")
    out = a.out / tag
    sim = cs.ConnectedSim(post_deal(a.seed), truth_error=err, out=out)
    cs.set_active(sim)
    name = a.slot + ("u" if a.layer == "upper" else "l")
    i = sim.tile_index(name)
    before = {n: sim.tile_state(sim.tile_index(n)) for n in sim.tile_names if n[:3] == a.slot or n[:1] != "W"}
    row = click_target(sim, a.slot, a.layer)
    sim.note(f"website click -> {row['layout']['slot']} {row['layout']['layer']} at {row['geometry']['center_mm']}")
    dest = cs.CELLS[a.dest]["xy"]
    job, res = run_pick(sim, a.arm, row, None if a.dry else dest, dry=a.dry)
    after = sim.tile_state(i)
    moved = [n for n, s in before.items() if n != name and
             np.linalg.norm(np.array(sim.tile_state(sim.tile_index(n))["xyz_mm"]) - s["xyz_mm"]) > 1]
    miss = float(np.linalg.norm(np.array(after["xyz_mm"][:2]) - dest))
    ok = (not a.dry and res["stopped"] is None and miss <= 8 and after["state"] == "down" and not moved
          and after["xyz_mm"][2] < 10)
    report = dict(arm=a.arm, slot=a.slot, layer=a.layer, dest=a.dest, truth_error=err, click=row, result=res,
                  tile_after=after, dest_xy=list(dest), miss_mm=round(miss, 1), others_moved=moved, success=bool(ok),
                  notes=sim.notes, simplifications="kinematic tiles (follow closed jaws, drop flat on release)")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    video = sim.write_video(out / f"{tag}.mp4")
    print(json.dumps(dict(success=report["success"], stopped=res["stopped"], miss_mm=report["miss_mm"],
                          tile_after=after, robot_s=res["robot_s"], wall_s=res["wall_s"], video=str(video)), indent=1))


if __name__ == "__main__":
    main()
