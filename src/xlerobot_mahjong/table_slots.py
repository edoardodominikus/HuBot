"""Physical positions for immutable rules snapshots. Each move has one source and destination."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from engine.wall import shuffled_wall


@dataclass(frozen=True)
class TileMove:
    seat: int
    face: int
    source: tuple
    target: tuple
    kind: str


def racks(game):
    if hasattr(game, "physical_racks"):
        return game.physical_racks
    return tuple(tuple(hand) + (None,) * (17 - len(hand)) for hand in game.hands)


def wall_interval(game):
    # The 64 dealt hand tiles leave 80 wall tiles before the dealer takes one.
    # The referee counts every ordinary draw, including flowers drawn at the head.
    head = 1 + sum(game.n_draws)
    return head, head + len(game.wall)


def wall_source(head, tail, live):
    index = head if live else tail - 1
    stack = index // 2
    layers = min(tail, 2 * stack + 2) - max(head, 2 * stack)
    return ("stock", stack, layers)


def dealer_draws(game):
    """Recover the dealer's actual extra tile from the shuffle used by the referee."""
    deck = shuffled_wall(Random(game.seed))
    seat = game.dealer
    extra = deck[64]
    # Initial replacements take the tail in the referee's recorded flower order.
    replacements = dict(
        zip(
            (e["tile"] for e in game.events if e["type"] == "FLOWER"),
            reversed(deck[65:]),
        )
    )
    chain = []
    while extra in replacements:
        chain.append(extra)
        extra = replacements[extra]
    rows = [list(row) for row in racks(game)]
    rows[seat].remove(extra)
    rows[seat].append(extra)
    game.physical_racks = tuple(map(tuple, rows))
    head = 0
    tail = 1 + len(game.wall) + len(chain)
    moves = []
    for i, t in enumerate([*chain, extra]):
        source = wall_source(head, tail, i == 0)
        if i == 0:
            head += 1
        else:
            tail -= 1
        if i < len(chain):
            moves.append(
                TileMove(
                    seat,
                    t,
                    source,
                    ("flower", seat, game.flowers[seat].index(t)),
                    "FLOWER",
                )
            )
        else:
            moves.append(TileMove(seat, t, source, ("hand", seat, 16), "DEAL"))
    return moves


def track_transition(before, game, events):
    rows = [list(row) for row in racks(before)]
    moves = []
    upgraded = set()

    def take(seat, tile):
        row = rows[seat]
        index = 16 if row[16] == tile else row.index(tile)
        row[index] = None
        return ("hand", seat, index)

    def upgrade(seat, value):
        for i, group in enumerate(game.melds[seat]):
            if (seat, i) in upgraded or i >= len(before.melds[seat]):
                continue
            if (
                group.type.value == "ADD_KONG"
                and before.melds[seat][i].type.value == "PON"
                and group.tiles[0] == value
            ):
                moves.append(
                    TileMove(
                        seat,
                        value,
                        take(seat, value),
                        ("group", seat, i, 3),
                        "ADD_KONG",
                    )
                )
                upgraded.add((seat, i))

    if before.rob_kong and game.rob_kong != before.rob_kong:
        upgrade(*before.rob_kong)
    group_counts = [len(gs) for gs in before.melds]
    head, tail = wall_interval(before)
    live_draws = sum(game.n_draws) - sum(before.n_draws)
    flower_claims = {
        e["tile"]: e["player"] for e in events if e["type"] == "FLOWER_ROB"
    }
    for e in events:
        seat, value, kind = e["player"], e["tile"], e["type"]
        if kind in ("DISCARD", "TING"):
            source = take(seat, value)
            moves.append(
                TileMove(
                    seat,
                    value,
                    source,
                    ("discard", seat, len(before.discards[seat])),
                    kind,
                )
            )
            if seat == 0 and rows[seat][16] is not None:
                draw = rows[seat][16]
                rows[seat][16], rows[seat][source[2]] = None, draw
                moves.append(TileMove(seat, draw, ("hand", seat, 16), source, "REFILL"))
        elif kind in ("DRAW", "FLOWER"):
            live = live_draws > 0
            source = wall_source(head, tail, live)
            if live:
                head += 1
                live_draws -= 1
            else:
                tail -= 1
            if kind == "FLOWER":
                owner = flower_claims.get(value, seat)
                target = ("flower", owner, game.flowers[owner].index(value))
                moves.append(TileMove(seat, value, source, target, kind))
                continue
            slot = 16 if rows[seat][16] is None else rows[seat].index(None)
            rows[seat][slot] = value
            moves.append(TileMove(seat, value, source, ("hand", seat, slot), kind))
        elif kind == "FLOWER_ROB" and value in before.flowers[e["from"]]:
            source = ("flower", e["from"], before.flowers[e["from"]].index(value))
            target = ("flower", seat, game.flowers[seat].index(value))
            moves.append(TileMove(seat, value, source, target, kind))
        elif kind in ("CHI", "PON", "KONG"):
            if e.get("kind") == "ADD_KONG":
                upgrade(seat, value)
                continue
            group_index = group_counts[seat]
            group_counts[seat] += 1
            faces = e.get("tiles") or [value] * (4 if kind == "KONG" else 3)
            called = faces.index(value) if "from" in e else None
            for i, tile in enumerate(faces):
                if i == called:
                    source = ("discard", e["from"], len(before.discards[e["from"]]) - 1)
                else:
                    source = take(seat, tile)
                moves.append(
                    TileMove(
                        seat,
                        tile,
                        source,
                        ("group", seat, group_index, i),
                        e.get("kind", kind),
                    )
                )
    # A winning discard (or robbed Kong) can change two hands without a DRAW.
    for seat, row in enumerate(rows):
        actual = Counter(t for t in row if t is not None)
        expected = Counter(game.hands[seat])
        if actual != expected and game.phase.value != "ENDED":
            raise ValueError("Physical rack diverged from the rules")
        for t in (actual - expected).elements():
            take(seat, t)
        for t in (expected - actual).elements():
            row[row.index(None)] = t
    game.physical_racks = tuple(map(tuple, rows))
    game.tile_moves = tuple(moves)
