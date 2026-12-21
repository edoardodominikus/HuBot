"""Which hand slots can each arm push face up at the hu? IK only, no motion, no video.

Same table and hand as demos/two_arm_round.py --hu-only (winning tile in spare slot 17). For every slot,
each arm tries the same push path search as the two-arm hu (TwoArmRound.push_path_for). The right arm is
limited the way --right-limits says. Collisions are not checked here; the full round still checks them.

    PYTHONPATH=src:.:scripts python -m demos.hu_reach_scan --right-limits reviewed flex

Writes outputs/hu_reach_scan/<jaw>/result.json.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from demos.lack_taiwanese_turn import TurnFailed
from demos.left_arm_round import (
    ROOT,
    WIN_TILE,
    add_round_options,
    apply_round_options,
    round_tag,
)
from demos.two_arm_round import TwoArmRound


def scan(out, limits, slots=None, sides=("left", "right")):
    game = TwoArmRound(out, False, "unused.mp4", limits)
    try:
        s = game.scene
        tile = next(t for t in game.wall if game.identities[t] == WIN_TILE)
        s.set_tile_pose(tile, np.array(s.config["spare_slot_pose"], float))
        mujoco.mj_forward(s.model, s.data)
        s.step(0.4)
        hand = {**game.hand, 17: tile}
        park = {"left": game.park, "right": game.right_park}
        rows = {}
        for slot in sorted(hand):
            if slots and slot not in slots:
                continue
            row = {"tile": game.identities[hand[slot]]}
            for side in sides:
                seed = s.data.ctrl[game.arms[side].aids].copy()
                try:
                    _, tilt = game.push_path_for(side, hand[slot], seed, park[side])
                    row[side] = f"ok (tilt {tilt})"
                except TurnFailed as exc:
                    row[side] = "no: " + str(exc).split(": ", 1)[-1]
            rows[slot] = row
            print(f"  {limits:8s} slot {slot:2d} {row['tile']:3s}  left {row.get('left', '-')[:40]:40s}  right {row.get('right', '-')[:40]}", flush=True)
        return rows
    finally:
        game.scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/hu_reach_scan")
    parser.add_argument("--right-limits", nargs="+", default=["reviewed", "flex"], choices=("reviewed", "flex", "mjcf"))
    parser.add_argument("--slots", type=int, nargs="+", help="only these hand slots (17 = the winning tile)")
    parser.add_argument("--sides", nargs="+", default=["left", "right"], choices=("left", "right"))
    add_round_options(parser)
    args = parser.parse_args()
    apply_round_options(args)
    out = args.output_dir / round_tag(args)
    if args.slots:
        out = out / ("slots_" + "_".join(map(str, args.slots)) + "_" + "_".join(args.sides))
    out.mkdir(parents=True, exist_ok=True)
    result = {"jaw": args.jaw, "note": "IK only (push_path_for), no collision check", "limits": {}}
    for k, limits in enumerate(args.right_limits, 1):
        print(f"progress {k}/{len(args.right_limits)}", flush=True)
        t0 = time.time()
        rows = scan(out, limits, args.slots, args.sides)
        result["limits"][limits] = {
            "slots": rows,
            "right_ok": [s for s, r in rows.items() if r.get("right", "").startswith("ok")],
            "left_ok": [s for s, r in rows.items() if r.get("left", "").startswith("ok")],
            "seconds": round(time.time() - t0, 1)}
        print(json.dumps({limits: {k2: v for k2, v in result["limits"][limits].items() if k2 != "slots"}}), flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
