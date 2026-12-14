"""One shared Taiwanese match. All mutations are serialized by the HTTP service."""

import secrets
from collections import Counter
from dataclasses import replace

from engine.actions import encode_action
from engine.game import Phase, acting_players, apply_action, get_legal_actions
from engine.match import finish_hand, new_match, start_hand

from .engine_player import ENGINE_FACES, robot_action
from .table_slots import racks, track_transition

WINDS = ("East", "South", "West", "North")
CHI_OFFSETS = {"CHI_LOW": (-2, -1), "CHI_MID": (-1, 1), "CHI_HIGH": (1, 2)}


class TableError(ValueError):
    pass


def face(tile):
    return ENGINE_FACES[tile] if tile is not None else None


def robot_rack(game):
    """Match the rendered rack order, keeping a fresh draw in the last slot."""
    return [t for t in racks(game)[0] if t is not None]


def action_choice(action, state):
    kind = action.type.value
    label = {"HU": "Declare Hu", "PON": "Pong", "PASS": "Pass"}.get(kind, kind.title())
    if kind in CHI_OFFSETS:
        tile = state.last_discard[1]
        sequence = sorted([tile, *(tile + offset for offset in CHI_OFFSETS[kind])])
        label = "Chi " + " ".join(face(t) for t in sequence)
    elif action.tile is not None:
        label += " " + face(action.tile)
    return dict(
        id=encode_action(action), kind=kind, tile=face(action.tile), label=label
    )


class PlayerTable:
    def __init__(self):
        self.last_decision = None
        self.players = {}
        self.names = {0: "HuBot"}
        self.match = new_match()
        self.practice = False
        self.game = None
        self.revision = 0
        self.pending_draw = None

    def join(self, key, name):
        if key in self.players:
            return
        if self.practice and self.game and self.game.phase != Phase.ENDED:
            raise TableError("A hand is in progress. Join between hands.")
        seat = next((p for p in (1, 2, 3) if p not in self.players.values()), None)
        if seat is None:
            raise TableError("All three player seats are occupied.")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 24:
            raise TableError("Enter a name of 1 to 24 characters.")
        self.players[key] = seat
        self.names[seat] = name.strip()
        self.revision += 1

    def command(self, key, revision, command, choice=None):
        if key not in self.players:
            raise TableError("Join a seat first.")
        if revision != self.revision:
            raise TableError("The table changed. Check the current choices.")
        seat = self.players[key]
        if command == "leave":
            del self.players[key]
            del self.names[seat]
            if self.practice and self.pending_draw == seat:
                self.pending_draw = None
            if not self.players:
                self.game = None
                self.practice = False
                self.pending_draw = None
                self.match = new_match()
        elif command in ("deal", "practice"):
            if key != next(iter(self.players)) or (
                self.game and self.game.phase != Phase.ENDED
            ):
                raise TableError("Only the host can deal between hands.")
            if command == "deal" and len(self.players) != 3:
                raise TableError("Three people must join to deal with HuBot.")
            self.practice = command == "practice" and len(self.players) < 3
            if self.match.finished:
                self.match = new_match()
            self.game = start_hand(self.match, seed=secrets.randbits(63))
            self.pending_draw = None
            if self.game.phase == Phase.ENDED:
                self.match = finish_hand(self.match, self.game)
        elif command == "draw" and self.pending_draw == seat:
            self.pending_draw = None
        elif command == "action" and self.game and self.pending_draw is None:
            action = next(
                (
                    a
                    for a in get_legal_actions(self.game, seat)
                    if encode_action(a) == choice and type(choice) is int
                ),
                None,
            )
            if action is None:
                raise TableError("That action is unavailable for your seat.")
            self.apply(seat, action)
            return
        else:
            raise TableError("That control is unavailable now.")
        self.revision += 1

    def apply(self, seat, action):
        before = self.game
        game, events = apply_action(before, seat, action)
        track_transition(before, game, events)
        self.game = game
        self.pending_draw = None
        if self.game.phase == Phase.ENDED:
            self.match = finish_hand(self.match, self.game)
        elif (
            self.game.phase == Phase.DISCARD
            and self.game.turn != 0
            and (not self.practice or self.game.turn in self.players.values())
        ):
            if any(
                e["type"] == "DRAW" and e["player"] == self.game.turn for e in events
            ):
                self.pending_draw = self.game.turn
        self.revision += 1

    def robot_waiting(self):
        return self.game is not None and 0 in acting_players(self.game)

    def play_observation(self, hand, offered, *, observed_rivers=None):
        if not self.robot_waiting():
            raise TableError("The robot decision has expired.")
        g = self.game
        if list(hand) != list(map(face, robot_rack(g))):
            raise TableError(
                "Rack scan disagrees with the dealt hand. Inspect the reader and rescan."
            )
        target = g.rob_kong if g.phase == Phase.ROB_KONG else g.last_discard
        if g.phase != Phase.DISCARD and (not target or offered != face(target[1])):
            raise TableError(
                "The offered tile was not confirmed. Inspect the public reader and rescan."
            )
        # The referee checks consistency. Only camera labels enter the strategy rack.
        observed = replace(g, hands=[[ENGINE_FACES.index(f) for f in hand], [], [], []])
        if observed_rivers is not None:
            observed = replace(
                observed,
                discards=[
                    [ENGINE_FACES.index(label) for label in river]
                    for river in observed_rivers
                ],
            )
        if g.phase == Phase.RESPONSE:
            tile = ENGINE_FACES.index(offered)
            seat = target[0]
            rivers = [list(pile) for pile in observed.discards]
            if not rivers[seat] or rivers[seat][-1] != tile:
                raise TableError(
                    "Offered tile disagrees with the visual discard history."
                )
            rivers[seat][-1] = tile
            observed = replace(observed, last_discard=(seat, tile), discards=rivers)
        choices = get_legal_actions(g, 0)
        report = dict(observed_tiles=len(hand), offered=offered)
        action = robot_action(observed, choices, 0, report=report)
        self.apply(0, action)
        self.last_decision = report

    def bot_move(self):
        if self.game is None:
            return False
        for seat in acting_players(self.game):
            if seat != 0 and self.practice and seat not in self.players.values():
                choices = get_legal_actions(self.game, seat)
                self.apply(seat, robot_action(self.game, choices, seat))
                return True
        return False

    def view(self, key):
        me = self.players.get(key)
        g = self.game
        seats = []
        for seat in range(4):
            name = self.names.get(
                seat,
                f"Computer {seat}" if self.practice and g else "Open seat",
            )
            row = dict(
                id=seat,
                name=name,
                wind=WINDS[g.seat_wind(seat) if g else seat],
                human=seat in self.players.values(),
                robot=seat == 0,
                score=self.match.scores[seat],
            )
            if g:
                row.update(
                    count=len(g.hands[seat]),
                    status=(
                        "Hand complete"
                        if g.phase == Phase.ENDED
                        else "Waiting"
                        if seat not in acting_players(g)
                        else "Draw tile"
                        if self.pending_draw == seat
                        else "Choose discard or declare"
                        if g.phase == Phase.DISCARD
                        else "Respond to claim"
                    ),
                    rack_triplets=[
                        face(t)
                        for t, count in Counter(g.hands[seat]).items()
                        if count >= 3
                    ]
                    if seat in (0, me) and self.pending_draw != seat
                    else [],
                    discards=list(map(face, g.discards[seat])),
                    flowers=list(map(face, g.flowers[seat])),
                    ting=g.declared_ting[seat],
                    melds=[
                        dict(
                            kind=m.type.value,
                            tiles=list(map(face, m.tiles))
                            if m.is_exposed or seat in (0, me)
                            else [None] * len(m.tiles),
                        )
                        for m in g.melds[seat]
                    ],
                )
            seats.append(row)
        between = g is None or g.phase == Phase.ENDED
        data = dict(
            revision=self.revision,
            me=me,
            seats=seats,
            phase=g.phase.value if g else "LOBBY",
            can_join=(between or not self.practice)
            and me is None
            and len(self.players) < 3,
            practice=self.practice,
            can_deal=between
            and len(self.players) == 3
            and key == next(iter(self.players), None)
            and me is not None,
            can_practice=between
            and len(self.players) < 3
            and me is not None
            and key == next(iter(self.players)),
            finished=self.match.finished,
        )
        if not g:
            return data
        draw = self.pending_draw == me and me is not None
        hand = list(g.hands[me]) if me is not None else []
        if draw:
            hand.remove(g.last_draw)
        event_log = []
        for e in g.events[-40:]:
            hidden = (
                e.get("private") and (e["player"] != me or (draw and e is g.events[-1]))
            ) or (e.get("kind") == "AN_KONG" and e["player"] != me)
            event_log.append(
                dict(
                    kind=e["type"],
                    seat=e["player"],
                    tile=None if hidden else face(e["tile"]),
                )
            )
        result = None
        if g.result:
            result = dict(
                kind=g.result["kind"],
                winner=g.result.get("winner"),
                self_draw=g.result.get("self_draw"),
                loser=g.result.get("loser"),
                winning_tile=face(g.result.get("win_tile")),
                payments=g.result["payments"],
                hand=list(map(face, g.result.get("hand", []))),
                tai=g.result.get("tai_breakdown", []),
            )
        target = g.rob_kong if g.phase == Phase.ROB_KONG else g.last_discard
        choices = get_legal_actions(g, me) if me is not None and not draw else []
        data.update(
            robot_hand=list(map(face, robot_rack(g))),
            robot_slots=list(map(face, racks(g)[0])),
            hand=sorted(map(face, hand), key=ENGINE_FACES.index),
            actions=[action_choice(a, g) for a in choices],
            can_draw=draw,
            dealer=g.dealer,
            turn=g.turn,
            wall=g.drawable(),
            round_wind=WINDS[g.round_wind],
            game_id=g.game_id,
            events=event_log,
            result=result,
            target=dict(seat=target[0], tile=face(target[1])) if target else None,
            drawn=face(g.last_draw)
            if g.phase == Phase.DISCARD and g.turn == me and not draw
            else None,
        )
        return data
