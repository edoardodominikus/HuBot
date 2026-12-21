"""From the confirmed game to HuBot's next task. A plan for people and for the supervised coordinator, never a command.

task()     what the arms should do now: draw, discard or claim, with source, destination and a suggested arm
refresh()  keeps one SupervisedTurn (Codex, scripts/supervised_turn.py) for HuBot's current draw. It can only be
           carried out through an approved supervisor plan, exactly as before. Nothing here opens or moves an arm.
"""

from collections import Counter

from scripts.connected_wall import stacks
from scripts.table_advisor import draw_hint, marks_for


def wall_arm(slot):
    """Same rule as CollaborativeTurn: the arm on the side of that stack takes the tile."""
    x = next(x for k, x, *_ in stacks() if k == slot)
    return "right" if x >= 275 else "left"


def rack_slots(rack, tiles):
    """Rack places to take these tiles from, rightmost first (the rule Codex used for the discard)."""
    left = list(enumerate(rack or [], 1))
    out = []
    for t in tiles:
        hit = next(((i, x) for i, x in reversed(left) if x == t), None)
        if hit is None:
            return None
        left.remove(hit)
        out.append(f"H{hit[0]:02}")
    return out


def task(plan, records, state, table, pose, layout):
    """None when HuBot has nothing to do. The arm is an estimate by table side, not a reachability check."""
    kind = plan.get("robot")
    if not kind:
        return None
    places = {k: (x, y) for k, x, y in marks_for(layout)}
    out = dict(kind=kind, motion_allowed=False, sequence=state["sequence"])
    if kind == "draw":
        source = draw_hint(records, state["phase"])
        if not source:
            return None
        slot, layer = source.split()
        x, y = next((x, y) for k, x, y, *_ in stacks() if k == slot)
        z = 28 if layer == "upper" else 14
        flower = f"FL{len(state['robot_flowers']) + 1}"
        free = next((f"H{i:02}" for i, t in enumerate(table["rack"] or [], 1) if not t), None)
        out.update(arm=wall_arm(slot), source=source, slot=slot, layer=layer,
                   pin=pose.project([[y - 275, 275 - x, z]])[0].tolist(),
                   steps=[f"Take {source}", "Turn it over so the camera reads it",
                          f"Put it in the rack{' at ' + free if free else ''} (a flower goes to {flower})"])
    elif kind == "discard":
        tile = state["decision"]["tile"]
        rack = rack_slots(table["rack"], [tile])
        held = records[-1].get("held")            # drawn by the arms: it stands behind the hand
        if held:
            rack = None if held == tile else rack
            out.update(tile=tile, rack=rack, destination=plan.get("cell"), steps=[plan["text"]])
            return out
        out.update(tile=tile, rack=rack, destination=plan.get("cell"),
                   steps=[f"Take {tile} from the rack" + (f" at {rack[0]}" if rack else ""), f"Put it face up on {plan.get('cell')}"])
    else:
        meld = list(state["decision"].get("selected_meld") or ())
        own = list((Counter(meld) - Counter([plan["face"]])).elements())
        group = len(state["melds"][0]) + 1
        cells = [f"M{group}{i}" for i in range(1, len(meld) + 1)]
        x, y = places[plan["offered"]]
        rack = rack_slots(table["rack"], own)
        out.update(arm="left" if y >= 0 else "right", source=plan["offered"], layer="lower", tile=plan["face"],
                   pin=pose.project([[x, y, 14]])[0].tolist(), group=meld, rack=rack, destination=cells,
                   steps=[f"Take {plan['face']} from {plan['offered']}",
                          f"Take {' '.join(own)} from the rack" + (f" at {' '.join(rack)}" if rack else ""),
                          f"Put all {len(meld)} face up on {cells[0]} to {cells[-1]}",
                          "Take a replacement from the end of the wall" if len(meld) == 4 else "Then HuBot discards"])
    return out


def refresh(server, version):
    """Keep server.supervised_turn on the confirmed game. An attached or started task is never replaced."""
    from scripts.supervised_turn import SupervisedTurn

    advisor, supervisor = server.advisor, getattr(server, "supervisor", None)
    if supervisor is None or not version:
        return None
    now = getattr(server, "supervised_turn", None)
    if now and (now.pending or now.turn.coord.owner or now.turn.log and not now.turn.complete):
        return now
    with advisor.lock:
        records, state = advisor.flow.game()
    if not state or state["current_seat"] != 0 or state["phase"] not in ("awaiting_draw", "awaiting_replacement_draw") \
            or not draw_hint(records, state["phase"]):
        server.supervised_turn = None
        return None
    if now is None or now.turn.records != records:
        now = server.supervised_turn = SupervisedTurn(
            records, advisor.session["id"], advisor.pose.version, version, supervisor, advisor.layout)
    return now
