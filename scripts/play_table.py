"""Host one playable table with HuBot and up to three human players."""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
TILE_PICTURES = ROOT / "assets/textures/mahjong_scanned"
_tile_pictures = {}


def tile_picture(face, height=120):
    """JPEG bytes of the scanned picture of one tile face (1m .. 9s, 1z .. 7z, 1f .. 8f), None when there is none."""
    if face not in _tile_pictures:
        import cv2
        path = TILE_PICTURES / f"{face}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
        body = None
        if image is not None:
            small = cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            body = buf.tobytes() if ok else None
        _tile_pictures[face] = body
    return _tile_pictures[face]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from xlerobot_mahjong.player_table import PlayerTable, TableError, face  # noqa: E402
from xlerobot_mahjong.table_slots import TileMove, dealer_draws, racks  # noqa: E402


class GameServer(ThreadingHTTPServer):
    def __init__(self, address, cameras, *, fixed_camera=False, symmetric=True):
        self.camera_profile = (
            "fixed" if fixed_camera else ("symmetric" if symmetric else "raised")
        )
        self.table = PlayerTable()
        self.lock = threading.Lock()
        self.room = "/r/" + secrets.token_urlsafe(12) + "/"
        self.pictures = {}
        self.watching = {}
        self.camera_game = None
        self.camera_error = ""
        self.motion = None
        self.motion_label = ""
        self.placement = None
        self.physical = None
        self.motion_error = ""
        self.discard_memory = []
        self.pending_motion = None
        self.last_scan_game = None
        self.alternate_reader = False
        self.scan_game = None
        self.scan_status = ""
        self.scan_labels = {}
        self.scan_images = {}
        self.scan_versions = {}
        self.sensor_reports = {}
        self.wall_read = ""
        self.cameras = cameras
        self.stopped = threading.Event()
        super().__init__(address, GameHandler)

    def schedule_motion(self, before):
        """Called under lock after every rules mutation, including human passes."""
        game = self.table.game
        if game is not before:
            self.scan_game = None
            if game is None or before is None or game.game_id != before.game_id:
                self.scan_labels = {}
                self.scan_images = {}
                self.scan_versions = {}
                self.sensor_reports = {}
                self.table.last_decision = None
                self.wall_read = ""
                self.scan_status = ""
            self.pending_motion = None
        if game is None:
            self.physical = self.placement = None
            self.motion_error = ""
            self.motion = None
            self.motion_label = ""
            return
        if game is before:
            if (
                self.table.practice
                and self.placement
                and (
                    self.placement[1]
                    if isinstance(self.placement, tuple)
                    else self.placement
                )
                in (1, 2, 3)
                and (
                    self.placement[1]
                    if isinstance(self.placement, tuple)
                    else self.placement
                )
                not in self.table.players.values()
            ):
                self.placement = None
            return
        self.placement = None
        self.motion_error = ""
        self.physical = None
        opening = before is None or before.game_id != game.game_id
        moves = list(getattr(game, "tile_moves", ()))
        if opening:
            self.discard_memory = []
            if game.phase.value == "DISCARD":
                moves = dealer_draws(game)
        if moves:
            self.motion = before, game, moves
            origin = game if opening else before
            self.physical = dict(
                wall=game.drawable() + sum(m.source[0] == "stock" for m in moves),
                flowers=[list(p) for p in origin.flowers],
                racks=[list(row) for row in racks(origin)],
                discards=[list(pile) for pile in origin.discards],
                melds=[
                    [dict(kind=m.type.value, tiles=list(m.tiles)) for m in groups]
                    for groups in origin.melds
                ],
            )
            if opening:
                self.physical["racks"][game.dealer][16] = None
                for m in moves:
                    if m.kind == "FLOWER":
                        self.physical["flowers"][m.seat].remove(m.face)
            if moves[0].seat == 0 and moves[0].source[0] == "stock":
                self.pending_motion, self.motion = self.motion, None
            else:
                self.motion_label = "Placing tiles"

    def placed(self, move):
        board = self.physical
        if move.source[0] == "stock":
            board["wall"] -= 1
            if move.kind == "DRAW" and self.table.pending_draw == move.seat:
                self.table.pending_draw = None
        elif move.source[0] == "hand":
            board["racks"][move.seat][move.source[2]] = None
        elif move.source[0] == "flower":
            board["flowers"][move.source[1]].remove(move.face)
        elif move.source[0] == "discard":
            board["discards"][move.source[1]].pop(move.source[2])
            for entry in reversed(self.discard_memory):
                if entry["seat"] == move.source[1] and not entry.get("claimed"):
                    entry["claimed"] = True
                    break
        if move.target[0] == "hand":
            board["racks"][move.seat][move.target[2]] = move.face
        elif move.target[0] == "flower":
            board["flowers"][move.target[1]].insert(move.target[2], move.face)
        elif move.target[0] == "discard":
            board["discards"][move.seat].append(move.face)
        elif move.target[0] == "group":
            groups = board["melds"][move.seat]
            index = move.target[2]
            if index == len(groups):
                groups.append(dict(kind=move.kind, tiles=[]))
            groups[index]["kind"] = move.kind
            groups[index]["tiles"].append(move.face)

    def can_place(self, key):
        return (
            self.placement is not None
            and key in self.table.players
            and (self.placement == 0 or self.table.players[key] == self.placement)
        )

    def run_bots(self):
        while not self.stopped.wait(0.45):
            with self.lock:
                if (
                    not self.pending_motion
                    and self.motion is None
                    and self.scan_game is None
                ):
                    before = self.table.game
                    if self.table.bot_move():
                        self.schedule_motion(before)

    def camera_views(self):
        with self.lock:
            now = time.monotonic()
            return [name for name, seen in self.watching.items() if now - seen < 5] or [
                "table"
            ]

    def start_robot(self, key, revision):
        if key not in self.table.players or revision != self.table.revision:
            raise TableError("Join a seat and refresh the table.")
        if (
            (
                not self.table.robot_waiting()
                and not self.pending_motion
                and self.placement != "draw"
            )
            or (self.motion and self.placement != "draw")
            or self.scan_game
        ):
            raise TableError("HuBot cannot start now.")
        self.alternate_reader = (
            self.last_scan_game is self.table.game and not self.alternate_reader
        )
        self.last_scan_game = self.table.game
        if self.placement == "draw":
            self.placement = None
        self.scan_game = self.table.game if self.table.robot_waiting() else None
        self.scan_status = "Preparing camera scan" if self.scan_game else ""
        self.scan_labels = {}
        if self.pending_motion:
            self.motion, self.pending_motion = self.pending_motion, None
            self.motion_label = "HuBot is collecting its draw"
        self.table.revision += 1

    def scan(self, renderer, game, *, river_only=False, group=None, preview=False):
        import cv2

        views = renderer.scan_views(
            game, self.alternate_reader, river_only=river_only, group=group
        )
        if preview:
            # The camera worker also runs the arms. Never block it on an
            # optional detector job while the dealer's opening draw is pending.
            images = {}
            for name, (image, _) in views.items():
                ok, jpeg = cv2.imencode(".jpg", image)
                if not ok:
                    raise OSError("Could not encode opening preview")
                images[name] = jpeg.tobytes()
            with self.lock:
                if self.table.game is game:
                    self.scan_images.update(images)
                    for name in images:
                        self.scan_versions[name] = f"preview-{game.game_id}"
                        self.sensor_reports[name] = dict(
                            **renderer.sensor_views[name],
                            preview=True,
                            boxes=[],
                            slots=[],
                        )
            return

        with tempfile.TemporaryDirectory(prefix="hubot-scan-") as work:
            directory = Path(work)
            slots = {}
            for name, (image, centers) in views.items():
                if not cv2.imwrite(str(directory / (name + ".png")), image):
                    raise OSError("Could not save reader frame")
                slots[name] = centers
            if not slots:
                return
            (directory / "slots.json").write_text(json.dumps(slots))
            status = subprocess.check_output(["gpu-status"], text=True, timeout=45)
            queue = re.search(r"^Queue (.+): 2 slots$", status, re.MULTILINE)
            if not queue:
                raise TableError("Shared GPU queue must have two slots.")
            queue_socket = queue[1]
            job = subprocess.check_output(
                [
                    "tspgpu",
                    "-L",
                    "hubot-player-scan",
                    "bash",
                    "jobs/player_scan.sh",
                    work,
                ],
                cwd=ROOT,
                text=True,
                timeout=60,
            ).strip()
            if not job.isdecimal():
                raise TableError("Shared queue returned an invalid job ID.")
            with self.lock:
                if self.table.game is game:
                    status = f"Waiting for YOLO results · GPU job {job}"
                    if group is not None or river_only:
                        self.motion_label = status
                    elif self.scan_game is game:
                        self.scan_status = status
            print(f"HuBot reader job {job} · log: tsp -o {job}", flush=True)
            subprocess.run(
                ["tsp", "-w", job],
                check=True,
                env={**os.environ, "TS_SOCKET": queue_socket},
            )
            labels = json.loads((directory / "result.json").read_text())
            detections = json.loads((directory / "detections.json").read_text())
            images = {
                name: (directory / (name + ".jpg")).read_bytes() for name in slots
            }
        with self.lock:
            if self.table.game is not game:
                return
            for name in images:
                view = renderer.sensor_views[name]
                if name != "hubot_pov":
                    labels[name] = [
                        tile if status == "surface visible" else None
                        for tile, status in zip(
                            labels[name], view["visibility"], strict=True
                        )
                    ]
                self.sensor_reports[name] = dict(
                    **view,
                    job=job,
                    boxes=detections[name],
                    slots=labels[name] if name != "hubot_pov" else [],
                )
            self.scan_images.update(images)
            self.scan_versions.update({name: job for name in images})
            if group is not None:
                seat, index = group
                self.scan_labels.update(labels)
                if labels["meld_reader"] != list(
                    map(face, game.melds[seat][index].tiles)
                ):
                    raise TableError("Meld scan disagrees with the declared group.")
                return
            if river_only:
                label = labels["public_reader"][0]
                self.scan_labels.update(labels)
                if not game.last_discard or (renderer.observed_seat, label) != (
                    game.last_discard[0],
                    face(game.last_discard[1]),
                ):
                    raise TableError(
                        "Discard scan disagrees with the referee. Inspect the public reader and rescan."
                    )
                self.discard_memory.append(
                    dict(
                        seat=renderer.observed_seat,
                        tile=label,
                        xy=renderer.observed_xy,
                        job=job,
                    )
                )
                return
            if self.scan_game is game:
                self.scan_game = None
                self.scan_labels = labels
                scan = labels["rack_reader"]
                expected = list(map(face, racks(game)[0]))
                hidden = [
                    str(i + 1)
                    for i, status in enumerate(
                        renderer.sensor_views["rack_reader"]["visibility"]
                    )
                    if status in ("occluded", "outside frame", "unknown depth")
                ]
                if hidden:
                    raise TableError(
                        "Rack slots "
                        + ", ".join(hidden)
                        + " cannot be seen. Check the rack and rescan."
                    )
                if scan != expected:
                    raise TableError(
                        "Rack scan disagrees with physical slots. Inspect the overlay and rescan."
                    )
                if (
                    game.phase.value == "RESPONSE"
                    and renderer.observed_seat != game.last_discard[0]
                ):
                    raise TableError(
                        "Observed discard area disagrees with turn history. Rescan."
                    )
                rivers = [[] for _ in range(4)]
                for entry in self.discard_memory:
                    if not entry.get("claimed"):
                        rivers[entry["seat"]].append(entry["tile"])
                self.table.play_observation(
                    [t for t in scan if t is not None],
                    labels.get("public_reader", [None])[0],
                    observed_rivers=rivers,
                )
                self.table.last_decision["job"] = job
                self.schedule_motion(game)
                self.scan_status = f"YOLO confirmed move · GPU job {job}"

    def verify_placement(self, renderer, game, motion, group=None):
        while not self.stopped.is_set() and self.motion is motion:
            try:
                with self.lock:
                    self.motion_label = (
                        "Checking the placed meld with the camera"
                        if group
                        else "Reading the new discard"
                    )
                self.scan(renderer, game, group=group, river_only=group is None)
                break
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                with self.lock:
                    self.placement = 0
                    self.motion_label = f"Camera verification paused · {exc} · rescan"
                    self.alternate_reader = not self.alternate_reader
                while (
                    self.placement is not None
                    and self.motion is motion
                    and not self.stopped.wait(0.1)
                ):
                    pass

    def run_cameras(self):
        renderer = None
        previous = None
        preview_hand = None
        try:
            from demos import surfaceless_gl
            from demos.player_cameras import PlayerCameras

            surfaceless_gl.install()
            while not self.stopped.wait(0.08):
                with self.lock:
                    game, motion, scan = self.table.game, self.motion, self.scan_game
                    failed = self.motion_error
                if (
                    game is None
                    or failed
                    or (not self.cameras and scan is None and motion is None)
                    or (game is previous and motion is None and scan is None)
                ):
                    continue
                previous = game
                frame = 0
                error = ""
                try:
                    if renderer is None:
                        renderer = PlayerCameras(profile=self.camera_profile)
                        renderer.active_views = self.camera_views
                        renderer.streams = self.cameras
                    if self.cameras and preview_hand != game.game_id:
                        preview_hand = game.game_id
                        with self.lock:
                            opening = self.pending_motion or self.motion
                        if opening and (
                            opening[0] is None or opening[0].game_id != game.game_id
                        ):
                            pictures = renderer.frames(game, opening)
                            with self.lock:
                                if self.table.game is game:
                                    self.pictures = pictures
                                    self.camera_game = (
                                        game.game_id,
                                        len(game.events),
                                        0,
                                    )
                            try:
                                self.scan(renderer, game, preview=True)
                            except (
                                ValueError,
                                OSError,
                                subprocess.SubprocessError,
                            ) as exc:
                                with self.lock:
                                    if self.table.game is game:
                                        self.camera_error = (
                                            f"Opening camera scan failed · {exc}"
                                        )
                            continue
                    if motion:
                        for label, pictures in renderer.movements(*motion):
                            if self.stopped.is_set():
                                return
                            if isinstance(label, TileMove):
                                with self.lock:
                                    if self.motion is not motion:
                                        break
                                    self.placed(label)
                                if label.target[0] == "discard":
                                    self.verify_placement(renderer, game, motion)
                                elif label.target[0] == "group":
                                    seat, group, member = label.target[1:]
                                    if member + 1 == len(game.melds[seat][group].tiles):
                                        self.verify_placement(
                                            renderer, game, motion, (seat, group)
                                        )
                                continue
                            with self.lock:
                                if self.motion is not motion:
                                    break
                                self.placement = None
                                if isinstance(label, tuple):
                                    seat, label = label
                                    if seat == "draw" and self.scan_game is None:
                                        self.placement = seat
                                    elif isinstance(seat, tuple):
                                        if (
                                            not self.table.practice
                                            or seat[1] in self.table.players.values()
                                        ):
                                            self.placement = seat
                                    elif seat != "draw" and (
                                        seat == 0
                                        or not self.table.practice
                                        or seat in self.table.players.values()
                                    ):
                                        self.placement = seat
                                frame += 1
                                self.camera_game = (
                                    game.game_id,
                                    len(game.events),
                                    frame,
                                )
                                self.wall_read = renderer.last_wall_read
                                self.pictures.update(pictures)
                                self.motion_label = label
                                self.camera_error = ""
                            while self.placement is not None and not self.stopped.wait(
                                0.08
                            ):
                                with self.lock:
                                    if (
                                        self.placement is None
                                        or self.motion is not motion
                                    ):
                                        break
                            self.stopped.wait(0.055)
                    with self.lock:
                        if self.motion is motion:
                            self.motion = None
                            self.motion_label = ""
                            if motion is not None:
                                self.physical = None
                    if self.scan_game is game:
                        scan = game
                        with self.lock:
                            still_current = (
                                self.scan_game is game
                                and self.table.game is game
                                and self.motion is None
                                and self.pending_motion is None
                            )
                        if still_current:
                            self.scan(renderer, game)
                except Exception as exc:
                    with self.lock:
                        if self.table.game is game:
                            if motion is not None and self.motion is motion:
                                self.motion_error = str(exc)
                                self.motion_label = "Placement paused · " + str(exc)
                            self.scan_game = None
                            if scan is game:
                                self.scan_status = str(exc) or type(exc).__name__
                    error = str(exc)
                    print(f"Robot camera motion: {exc}", file=sys.stderr, flush=True)
                try:
                    pictures = (
                        renderer.frames(game, self.pending_motion)
                        if renderer and self.cameras and not self.motion_error
                        else {}
                    )
                except Exception as exc:
                    error = str(exc)
                    pictures = {}
                with self.lock:
                    if self.table.game is game and not self.motion_error:
                        self.pictures = pictures
                        self.camera_game = (
                            (game.game_id, len(game.events), frame + 1)
                            if pictures
                            else None
                        )
                        self.camera_error = error
                    if self.motion is motion and not self.motion_error:
                        self.motion = None
                        self.motion_label = ""
        finally:
            with self.lock:
                self.cameras = False
                self.motion = None
                self.motion_label = ""
            if renderer:
                renderer.scene.close()


class GameHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, mime, body):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def route(self):
        path = urlsplit(self.path).path
        return (
            path[len(self.server.room) :] if path.startswith(self.server.room) else None
        )

    def do_GET(self):
        route = self.route()
        if route == "":
            return self.reply(
                200,
                "text/html; charset=utf-8",
                (ROOT / "scripts/dashboard/play.html").read_bytes(),
            )
        if route == "state":
            with self.server.lock:
                camera = self.headers.get("X-Camera")
                if camera in ("table", "left", "right"):
                    self.server.watching[camera] = time.monotonic()
                data = self.server.table.view(self.headers.get("X-Player"))
                game = self.server.table.game
                data["camera_frame"] = self.server.camera_game
                data["current_frame"] = (
                    [game.game_id, len(game.events)] if game else None
                )
                data["discard_memory"] = self.server.discard_memory
                data["can_place"] = self.server.can_place(self.headers.get("X-Player"))
                board = self.server.physical if game else None
                if board:
                    data["wall"] = board["wall"]
                    data["drawn"] = None
                    data["robot_slots"] = list(map(face, board["racks"][0]))
                    data["robot_hand"] = [t for t in data["robot_slots"] if t]
                    me = data["me"]
                    if me is not None:
                        data["hand"] = [
                            face(t) for t in board["racks"][me] if t is not None
                        ]
                    for p, row in enumerate(data["seats"]):
                        row["flowers"] = list(map(face, board["flowers"][p]))
                        row["count"] = sum(t is not None for t in board["racks"][p])
                        row["rack_triplets"] = (
                            [
                                face(t)
                                for t, count in Counter(board["racks"][p]).items()
                                if t is not None and count >= 3
                            ]
                            if p in (0, me) and self.server.table.pending_draw != p
                            else []
                        )
                        if self.server.motion:
                            waiting = self.server.placement
                            if waiting is None:
                                row["status"] = (
                                    self.server.motion_label
                                    if p == 0
                                    else "Turn in progress"
                                )
                            elif waiting == 0:
                                row["status"] = "Player assistance needed"
                            elif waiting == "draw":
                                row["status"] = "Start HuBot’s draw"
                            elif waiting == ("human_draw", p):
                                row["status"] = "Draw tile"
                            else:
                                row["status"] = (
                                    "Place tile"
                                    if waiting == p
                                    else "Waiting for player"
                                )
                        row["discards"] = list(map(face, board["discards"][p]))
                        row["melds"] = [
                            dict(
                                kind=m["kind"],
                                tiles=[
                                    face(t)
                                    if m["kind"] != "AN_KONG" or p in (0, me)
                                    else None
                                    for t in m["tiles"]
                                ],
                            )
                            for m in board["melds"][p]
                        ]
                data["robot_motion"] = self.server.motion_label
                if self.server.motion:
                    data.update(
                        actions=[],
                        can_draw=self.server.placement == ("human_draw", data["me"]),
                        can_deal=False,
                        can_practice=False,
                    )
                data["scan_status"] = self.server.scan_status
                data["scan_versions"] = self.server.scan_versions.copy()
                data["sensor_reports"] = self.server.sensor_reports.copy()
                data["last_decision"] = self.server.table.last_decision
                data["wall_read"] = self.server.wall_read
                data["scan_labels"] = self.server.scan_labels
                data["scan_busy"] = self.server.scan_game is not None
                data["can_start_robot"] = bool(
                    (
                        self.server.table.robot_waiting()
                        or self.server.pending_motion
                        or self.server.placement == "draw"
                    )
                    and data["me"] is not None
                    and (not self.server.motion or self.server.placement == "draw")
                    and not self.server.scan_game
                )
                if self.server.scan_game:
                    data.update(actions=[], can_draw=False)
                data["cameras"] = self.server.cameras
                data["camera_error"] = self.server.camera_error
            return self.reply(200, "application/json", json.dumps(data).encode())
        if route and re.fullmatch(r"tiles/[1-9][mpszf]\.png", route):
            path = ROOT / "assets/textures/mahjong" / Path(route).name
            if path.is_file():
                return self.reply(200, "image/png", path.read_bytes())
        if route in ("camera/table", "camera/left", "camera/right"):
            with self.server.lock:
                body = self.server.pictures.get(route.split("/")[1])
            if body:
                return self.reply(200, "image/jpeg", body)
        if route in (
            "camera/rack_reader",
            "camera/public_reader",
            "camera/meld_reader",
            "camera/hubot_pov",
        ):
            with self.server.lock:
                body = self.server.scan_images.get(route.split("/")[1])
            if body:
                return self.reply(200, "image/jpeg", body)
        self.send_error(404)

    def do_POST(self):
        route = self.route()
        if route not in ("join", "command"):
            return self.send_error(404)
        key = self.headers.get("X-Player", "")
        if not re.fullmatch(r"[a-f0-9]{48}", key):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2048:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, UnicodeError):
            return self.send_error(400)
        with self.server.lock:
            try:
                if route == "join":
                    self.server.table.join(key, data.get("name"))
                elif data.get("command") == "draw" and self.server.motion:
                    seat = self.server.table.players.get(key)
                    if (
                        seat is None
                        or self.server.placement != ("human_draw", seat)
                        or data.get("revision") != self.server.table.revision
                    ):
                        raise TableError("Wait for your wall draw.")
                    self.server.placement = None
                    self.server.table.revision += 1
                elif data.get("command") == "place_tile":
                    if not self.server.can_place(
                        key
                    ) or self.server.table.revision != data.get("revision"):
                        raise TableError("This placement is unavailable.")
                    self.server.placement = None
                    self.server.table.revision += 1
                elif data.get("command") == "start_robot":
                    self.server.start_robot(key, data.get("revision"))
                else:
                    if (self.server.motion or self.server.scan_game) and data.get(
                        "command"
                    ) != "leave":
                        raise TableError("HuBot is finishing its move.")
                    before = self.server.table.game
                    self.server.table.command(
                        key,
                        data.get("revision"),
                        data.get("command"),
                        data.get("choice"),
                    )
                    self.server.schedule_motion(before)
            except TableError as error:
                return self.reply(
                    409, "application/json", json.dumps({"error": str(error)}).encode()
                )
        self.reply(200, "application/json", b"{}")


class CameraDebugHandler(GameHandler):
    """Local camera diagnostics with optional reviewed event logging."""

    def do_POST(self):
        advisor = getattr(self.server, "advisor", None)
        desk = getattr(self.server, "grasp_desk", None)
        planning = desk is not None and self.route() == "plan-grasp"
        supervisor = getattr(self.server, "supervisor", None)
        execution = supervisor is not None and self.route() == "execution"
        web_motion = getattr(self.server, "web_motion", None)
        if self.route() == "profiles":
            return self._profiles_post()
        motion = web_motion is not None and self.route() == "motion"
        if not motion and not execution and not planning and (not advisor or self.route() != "confirm-observation"):
            return self.send_error(405)
        if (
            self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        request = None
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024:
                raise ValueError("Invalid confirmation")
            request = json.loads(self.rfile.read(size))
            if motion:
                result = web_motion.command(request)
                return self.reply(200, "application/json", json.dumps(result, allow_nan=False).encode())
            if execution:
                result = supervisor.command(request)
                return self.reply(200, "application/json", json.dumps(result, allow_nan=False).encode())
            if planning:
                result = desk.request(self.server,request)
                return self.reply(200,"application/json",json.dumps(result,allow_nan=False).encode())
            if (
                not isinstance(request, dict)
                or not isinstance(request.get("bundle"), str)
                or not re.fullmatch("[0-9]{1,25}", request["bundle"])
            ):
                raise ValueError("Select an observation")
            if request.get("flow") is not None:
                if getattr(advisor, "flow", None) is None or not isinstance(request["flow"], dict):
                    raise ValueError("Start the dashboard with --auto-turns")
                result = advisor.flow.command(request["flow"])
            else:
                result = advisor.inspect(request["bundle"], request)
            return self.reply(200, "application/json", json.dumps(result).encode())
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if motion:
                web_motion.refused(request, exc)
            return self.reply(
                409, "application/json", json.dumps(dict(error=str(exc))).encode()
            )

    def _profiles_post(self):
        """Motion profile editor (scripts/motion_profiles.py). Writes its own files under outputs/. Only "activate" writes
        an arm's motion.json: an operator approved version, with a backup, refused while a dashboard run is active or any
        arm process runs (web_motion is only read for that). Never sends anything to an arm."""
        if (self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
                or self.headers.get("Content-Type") != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("Request too large")
            from scripts import motion_profiles
            result = motion_profiles.command(motion_profiles.service(), json.loads(self.rfile.read(size)),
                                             getattr(self.server, "web_motion", None))
            return self.reply(200, "application/json", json.dumps(result, allow_nan=False).encode())
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return self.reply(409, "application/json", json.dumps(dict(error=str(exc))).encode())

    def do_GET(self):
        route = self.route()
        if route in ("profiles", "profiles/bench"):     # read only; does not count as the control heartbeat
            from scripts import motion_benchmark, motion_profiles
            try:
                if route == "profiles":
                    body = motion_profiles.view(motion_profiles.service(),
                                                motion_profiles.telemetry(getattr(self.server, "web_motion", None)))
                else:
                    b = motion_benchmark.bench()
                    if b.state.get("state") == "idle" or (b.state.get("state") in ("ready", "error")
                                                          and "refresh=1" in urlsplit(self.path).query):
                        b.refresh()
                    body = b.view()
            except (OSError, ValueError, KeyError) as exc:
                return self.reply(409, "application/json", json.dumps(dict(error=str(exc))).encode())
            return self.reply(200, "application/json", json.dumps(body, allow_nan=False, default=str).encode())
        if route == "twin.js":
            return self.reply(200, "text/javascript; charset=utf-8", (ROOT/"scripts/dashboard/twin.js").read_bytes())
        if re.fullmatch(r"tiles/(?:[1-9][mps]|[1-7]z|[1-8]f)\.jpg", route or ""):
            # 2026-12-19, operator: the website shows our own scanned tile pictures (assets/textures/mahjong_scanned)
            # next to every tile name. Small JPEGs made once from the PNGs, kept in memory.
            body = tile_picture(Path(route).stem)
            if body is None:
                return self.send_error(404)
            return self.reply(200, "image/jpeg", body)
        if re.fullmatch(r"audio/[a-z_]{1,24}\.(?:mp3|flac)", route or ""):
            # call voices (scripts/clean_call_audio.py) and effects (scripts/make_sound_effects.py); no folders, so raw/ stays private
            path = ROOT / "assets/audio" / Path(route).name
            if path.is_file():
                return self.reply(200, "audio/flac" if path.suffix == ".flac" else "audio/mpeg", path.read_bytes())
            return self.send_error(404)
        if re.fullmatch(r"twin/(?:index|arms|live|fusion|audit|frame(?:/[0-9]{1,25})?|run/[0-9]{1,5}/[0-9]{1,7}|(?:cloud|rgb|left|right)/[0-9a-f]{24})", route or ""):
            if not hasattr(self.server, "twin"):
                return self.send_error(404)
            try:
                mime, data = self.server.twin.get(route[5:])
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError, StopIteration) as exc:
                return self.reply(409, "application/json", json.dumps(dict(error=str(exc) or "Incomplete evidence")).encode())
            return self.reply(200, mime, data)
        if route == "motion" and getattr(self.server, "web_motion", None) is not None:
            return self.reply(200, "application/json", json.dumps(self.server.web_motion.status(), allow_nan=False).encode())
        if route == "motion/wrist" and getattr(self.server, "web_motion", None) is not None:
            body = self.server.web_motion.wrist_view()   # display only; never sends anything to the arm
            if body is None:
                return self.send_error(404)
            return self.reply(200, "image/jpeg", body)
        if route == "execution" and hasattr(self.server, "supervisor"):
            result = dict(self.server.supervisor.status())
            if hasattr(self.server, "feedback"):
                result["feedback_errors"] = dict(self.server.feedback.errors)
            return self.reply(200, "application/json", json.dumps(result, allow_nan=False).encode())
        if route == "":
            return self.reply(
                200,
                "text/html; charset=utf-8",
                (ROOT / "scripts/dashboard/cameras.html").read_bytes(),
            )
        pin = re.fullmatch(r"pickup-check/(upper|lower)/([0-9]{1,4})/([0-9]{1,3})", route or "")
        if pin and hasattr(self.server, "pickup_check"):
            try:
                result = self.server.pickup_check.live(
                    self.server.feeds, (int(pin[2]), int(pin[3])), pin[1]
                )
                if hasattr(self.server,"grasp_desk"):
                    self.server.grasp_desk.remember(result)
            except ValueError as exc:
                result = dict(error=str(exc), motion_allowed=False)
            return self.reply(
                200, "application/json", json.dumps(result, allow_nan=False).encode()
            )
        if route == "live-yolo" and hasattr(self.server, "live_yolo"):
            return self.reply(
                200,
                "application/json",
                json.dumps(self.server.live_yolo.read()).encode(),
            )
        if route == "hand":   # tiles HuBot still needs to win, from the live rack, read only
            watch = getattr(self.server, "hand_watch", None)
            body = watch.view() if watch is not None else dict(state="off", text="Start the dashboard with --live-yolo")
            return self.reply(200, "application/json", json.dumps(body, allow_nan=False).encode())
        if route == "perception":   # D435i + MoGe-2 height maps and SAM 3 outlines, read only
            ov = getattr(self.server, "overhead", None)
            body = ov.view() if ov is not None else dict(state="off", error="Start the dashboard with --live-yolo and --pickup-check")
            return self.reply(200, "application/json", json.dumps(body, allow_nan=False).encode())
        if route == "diagnostics" or (route and route.startswith("diagnostics/")):
            from scripts.player_debug import status

            key = route.partition("/")[2]
            if key and (not key.isdecimal() or len(key) > 25):
                return self.send_error(404)
            return self.reply(
                200,
                "application/json",
                json.dumps(status(self.server, key or None)).encode(),
            )
        if route and route.startswith("recorded/") and self.server.debug_path:
            match = re.fullmatch(
                r"recorded/([0-9]{1,25})/(rgb|depth|left|right)", route
            )
            if not match:
                return self.send_error(404)
            key, channel = match.groups()
            folder = self.server.debug_path / "frames" / key
            path = folder / (channel + ".png")
            if not (folder / "bundle.json").is_file() or not path.is_file():
                return self.send_error(404)
            if channel == "depth":
                import cv2

                from scripts.d435i_preview import depth_preview

                img, _ = depth_preview(cv2.imread(str(path), -1))
                return self.reply(
                    200, "image/png", cv2.imencode(".png", img)[1].tobytes()
                )
            return self.reply(200, "image/png", path.read_bytes())
        if route and route.startswith("evidence/") and self.server.debug_path:
            key = route.split("/", 1)[1]
            if key.isdecimal() and len(key) < 32:
                path = self.server.debug_path / "detections" / (key + ".jpg")
                if path.is_file():
                    return self.reply(200, "image/jpeg", path.read_bytes())
            return self.send_error(404)
        if (
            route in ("rgb", "depth", "left", "right")
            and route not in self.server.feeds
        ):
            return self.reply(
                200, "application/json", b'{"error":"Disabled in this preview"}'
            )
        if route not in self.server.feeds:
            return self.send_error(404)
        from scripts.player_debug import preview
        data = preview(route, self.server.feeds[route], self.server.intrinsics)
        self.reply(200, "application/json", json.dumps(data).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        help="Hide live wrist and table streams. Keep YOLO decision scans.",
    )
    parser.add_argument(
        "--camera-debug",
        action="store_true",
        help="Show local D435i and wrist feeds only. No gameplay or motion.",
    )
    parser.add_argument(
        "--camera-set",
        choices=("rgb", "rgb-wrists", "rgbd", "rgbd-left", "rgbd-right", "all"),
        default="all",
        help="Isolate live camera startup in preview mode.",
    )
    parser.add_argument(
        "--camera-fps",
        type=int,
        choices=(10, 15, 30),
        default=15,
        help="Requested debug camera input rate. Resolution stays unchanged.",
    )
    parser.add_argument(
        "--advisor",
        action="store_true",
        help="Enable reviewed event logging and advice with a camera session. No motor transport.",
    )
    parser.add_argument(
        "--slide-layout",
        action="store_true",
        help="Use the experimental four row marks in camera advisor mode",
    )
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument(
        "--record-session",
        type=Path,
        help="New directory for timestamped four camera bundles.",
    )
    parser.add_argument(
        "--no-record-video",
        dest="record_video",
        action="store_false",
        help="With --record-session: do not write MP4 video of the four cameras (default: written to <session>/video).",
    )
    evidence.add_argument(
        "--review-session",
        type=Path,
        help="Review recorded evidence without opening cameras.",
    )
    parser.add_argument(
        "--pose", type=Path, help="Candidate marker_pose.json for this recording only."
    )
    parser.add_argument("--seconds", type=int, default=30)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--symmetric",
        action="store_true",
        default=True,
        help="Use the default 90 mm corner marks, shifted side racks and saved RGB pose.",
    )
    profiles.add_argument(
        "--raised-camera",
        dest="symmetric",
        action="store_false",
        help="Use the previous raised virtual camera and original arm layout.",
    )
    profiles.add_argument(
        "--fixed-camera",
        action="store_true",
        help="Simulate the measured D435i mount and park the left arm clear of the rack.",
    )
    parser.add_argument(
        "--live-yolo",
        action="store_true",
        help="Enable the private RGB feed for jobs/live_yolo.sh and queue that job automatically",
    )
    parser.add_argument("--no-yolo-job", dest="yolo_job", action="store_false",
                        help="With --live-yolo: open the socket but do not queue jobs/live_yolo.sh")
    parser.add_argument("--yolo-gpu", choices=("any", "0", "1"), default="any",
                        help="GPU for the automatic live YOLO job: any (tspgpu), 0 (tsp0) or 1 (tsp1)")
    parser.add_argument("--yolo-seconds", type=int, default=14400,
                        help="Longest live YOLO session; the job also ends when the dashboard closes")
    parser.add_argument("--pickup-check", nargs=2, type=Path, metavar=("POSE", "REGISTRATION"),
                        help="Read only RGBD surface check using a candidate pose and D435i factory geometry")
    parser.add_argument(
        "--arm-snapshot",
        nargs=2,
        type=Path,
        metavar=("SURVEY", "AUDIT_DIR"),
        help="Display nominal transforms and timestamped joint snapshots only",
    )
    parser.add_argument("--web-motion", action="store_true",
                        help="Let the website run supervised picks with the left or right arm (dry run first). Needs --arm-snapshot")
    parser.add_argument("--two-arm-coordinator", action="store_true",
                        help="WebMotion only, off by default. Check every motion command of every run against the other "
                             "arm (scripts/arm_coordinator.py) and stop both arms when one stops. Not a go for any run: "
                             "two runs at once need the MAHJONG_DUAL_ARM_ARCHITECTURE.md 6.4 entry tests first")
    parser.add_argument("--start-at-default", action="store_true",
                        help="WebMotion only. When the website is first opened, both arms go to their saved default "
                             "positions by themselves (left, then right, each after a 3 s countdown that Cancel stops) "
                             "and stay held there, ready for Next action. Once per start")
    parser.add_argument("--twin-feedback", action="store_true",
                        help="WebMotion only. Read both arms for the twin with exclusive serial handoff")
    parser.add_argument("--joint-feedback", action="store_true",
                        help="Read torque off encoder streams from both audited controllers")
    parser.add_argument("--empty-grid", type=Path,
                        help="RGB reference with empty public marks for advisor paper checks")
    parser.add_argument("--grid-registration", type=Path, help="Recorded depth registration for printed grid review")
    parser.add_argument("--twin-perception", type=Path, help="Saved frame keyed MoGe and SAM output for recorded review")
    parser.add_argument("--twin-run", type=Path, action="append", default=[], help="Separate calibrated controller events.json for recorded review")
    parser.add_argument("--twin-profile", nargs=2, action="append", metavar=("ARM", "FILE"), help="Archived motion profile for matching replay evidence only")
    parser.add_argument("--auto-human-discards", action="store_true", help="Record verified human discards in assigned rows and open claim review")
    parser.add_argument("--auto-turns", action="store_true",
                        help="Follow the whole hand: draws, discards, claims and HuBot's own tiles. People still answer for every claim. "
                             "Includes --auto-human-discards, keeps 90 s of frames, allows --seconds up to 14400")
    parser.add_argument("--twin-tcp", type=Path, help="Reviewed TCP validation report for this recording")
    args = parser.parse_args()
    if (args.twin_perception or args.twin_run or args.twin_tcp or args.twin_profile) and not (args.review_session and args.grid_registration):
        parser.error("Twin archives require --review-session and --grid-registration")
    if args.auto_turns and args.auto_human_discards:
        parser.error("--auto-turns already includes --auto-human-discards")
    if (args.auto_human_discards or args.auto_turns) and not (args.advisor and args.record_session and args.live_yolo
                                        and args.pickup_check and args.empty_grid and not args.review_session):
        parser.error("--auto-human-discards and --auto-turns require --advisor, --record-session, --live-yolo, --pickup-check and --empty-grid in live mode")
    if args.empty_grid and not (args.advisor and (args.pickup_check or (args.review_session and args.grid_registration))):
        parser.error("--empty-grid requires an advisor and either live pickup registration or review registration")
    if args.two_arm_coordinator and not args.web_motion:
        parser.error("--two-arm-coordinator requires --web-motion")
    if args.start_at_default and not args.web_motion:
        parser.error("--start-at-default requires --web-motion")
    if args.twin_feedback and not args.web_motion:
        parser.error("--twin-feedback requires --web-motion with live cameras and an arm snapshot")
    if args.web_motion and (not args.arm_snapshot or args.joint_feedback or args.review_session):
        parser.error("--web-motion needs --arm-snapshot and live cameras, and cannot share the bus with --joint-feedback")
    if args.joint_feedback and not args.arm_snapshot:
        parser.error("--joint-feedback requires --arm-snapshot")
    if args.arm_snapshot and not args.pickup_check:
        parser.error("--arm-snapshot requires --pickup-check")
    if args.pickup_check and (
        not args.camera_debug
        or args.review_session
        or args.camera_set in ("rgb", "rgb-wrists")
    ):
        parser.error("--pickup-check requires live RGB and depth in camera debug mode")
    if args.live_yolo and (not args.camera_debug or args.review_session):
        parser.error("--live-yolo requires a live camera preview with RGB")
    if (
        args.record_session or args.review_session or args.pose
    ) and not args.camera_debug:
        parser.error("Session options require --camera-debug")
    if args.slide_layout and not args.advisor:
        parser.error("--slide-layout requires --advisor")
    if args.advisor and not (args.record_session or args.review_session):
        parser.error("--advisor needs --record-session or --review-session")
    if args.camera_set != "all" and (
        not args.camera_debug or args.record_session or args.review_session
    ):
        parser.error("Camera subsets require live preview without recording.")
    if bool(args.record_session) != bool(args.pose) or not 1 <= args.seconds <= (14400 if args.auto_turns else 600):
        parser.error("Pair --record-session with --pose and choose 1 to 600 seconds (14400 with --auto-turns).")
    if args.camera_debug:
        if (
            args.host != "127.0.0.1"
            or args.no_cameras
            or args.fixed_camera
            or not args.symmetric
        ):
            parser.error("Use --camera-debug on 127.0.0.1 without simulator options.")
        from scripts.player_debug import serve

        if (
            args.live_yolo
            or args.pickup_check
            or args.record_session
            or args.review_session
            or args.camera_set != "all"
            or args.camera_fps != 15
        ):
            return serve(CameraDebugHandler, args.port, args)
        return serve(CameraDebugHandler, args.port)
    # Pin the interactive renderer to the CPU. Long-lived rooms don't reserve a GPU.
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = (
        "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    )
    with GameServer(
        (args.host, args.port),
        not args.no_cameras,
        fixed_camera=args.fixed_camera,
        symmetric=args.symmetric,
    ) as server:
        print(
            f"Player room http://{args.host}:{server.server_port}{server.room}",
            flush=True,
        )
        threads = [threading.Thread(target=server.run_bots, daemon=True)]
        threads.append(threading.Thread(target=server.run_cameras, daemon=True))
        for worker in threads:
            worker.start()
        try:
            server.serve_forever()
        finally:
            server.stopped.set()
            for worker in threads:
                worker.join()


if __name__ == "__main__":
    main()
