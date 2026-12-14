"""Run a single CPU contact turn, logging helper requests as failures before any manual transfer."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from demos import player_contact
from demos.player_cameras import PlayerCameras
from scripts.play_table import GameServer
from xlerobot_mahjong.player_table import PlayerTable, face, robot_rack


def run(seed, emit, wall="default"):
    room = PlayerTable()
    for name in ("Ada", "Bo", "Cy"):
        room.join(name, name)
    with patch("secrets.randbits", return_value=seed):
        room.command("Ada", room.revision, "deal")
    server = GameServer.__new__(GameServer)
    server.table = room
    server.cameras = True
    server.last_scan_game = None
    server.alternate_reader = False
    server.motion = None
    server.schedule_motion(None)
    server.start_robot("Ada", room.revision)
    c = PlayerCameras()
    c.streams = False
    if wall != "default":
        from scripts.connected_wall import configure

        first = c.stacks[0].copy()
        configure(c)
        if wall == "staged":
            c.stacks[0] = first
    # Trace the actual carried object and the target, without modifying IK limits.
    original = player_contact.place_held

    def monitor(scene, arm, tile, park, settings, tracker, **kw):
        emit(
            event="lifted",
            side=arm.side,
            tile=tile,
            xyz_mm=(1000 * scene.tile_pose(tile)[:3]).tolist(),
            goal=settings["center_m"],
        )
        try:
            return original(scene, arm, tile, park, settings, tracker, **kw)
        except ValueError as err:
            emit(
                event="placement_rejected",
                error=str(err),
                neighbor_mm=1000 * tracker.max_drift,
                arm_contacts=tracker.arm_arm_steps,
                table_contacts=tracker.arm_table_steps,
            )
            raise

    try:
        with patch.object(player_contact, "place_held", monitor):
            for phase in ("opening", "discard"):
                moves = server.motion[-1]
                emit(
                    event="plan",
                    phase=phase,
                    moves=[
                        dict(kind=m.kind, source=m.source, target=m.target)
                        for m in moves
                    ],
                )
                last = None
                for label, _ in c.movements(*server.motion):
                    if isinstance(label, tuple):
                        emit(event="intervention_requested", reason=str(label))
                        return False
                    if label != last:
                        emit(event="stage", label=str(label))
                        last = label
                if phase == "opening":
                    before = room.game
                    # Exercise legal scheduling in simulation alone, bypassing inference.
                    room.play_observation(list(map(face, robot_rack(before))), None)
                    emit(event="simulated_referee_labels", decision=room.last_decision)
                    server.schedule_motion(before)
                    c.remember_rivers = lambda: None
        if hasattr(c, "last_slide"):
            emit(event="verified_slide", metrics=c.last_slide)
        emit(event="completed")
        return True
    finally:
        c.scene.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--seed", type=int, default=24)
    p.add_argument(
        "--wall", choices=("default", "connected", "staged"), default="default"
    )
    args = p.parse_args()
    with args.log.open("x") as f:

        def emit(**row):
            print(
                json.dumps(
                    dict(source="simulation", seed=args.seed, wall=args.wall, **row)
                ),
                file=f,
                flush=True,
            )

        ok = run(args.seed, emit, args.wall)
    raise SystemExit(0 if ok else 2)
