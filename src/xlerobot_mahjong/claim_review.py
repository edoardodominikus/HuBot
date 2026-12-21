"""Public claim declarations, bound to a single discard. No wall or hidden hands."""

from engine.game import _closest

EVENTS = {
    "PASS": "NO_CLAIM_CONFIRMED",
    "PON": "PONG_CONFIRMED",
    "KONG": "KONG_CONFIRMED",
    "CHI": "CHI_CONFIRMED",
    "HU": "HU_CONFIRMED",
}


def window(state, remaining):
    if not state or state["phase"] != "awaiting_response":
        return None
    d = state["last_discard"]
    origin = d["seat"]
    if origin != state["current_seat"]:
        raise ValueError("Wrong pending discard")
    options = {}
    for i in (1, 2, 3):
        seat = (origin + i) % 4
        if seat == 0:
            action = state["decision"]["action"].split("_")[0]
            allowed = {
                row["action"].split("_")[0] for row in state["decision"]["candidates"]
            }
            if action not in allowed or "PASS" not in allowed:
                raise ValueError("Invalid rule engine response")
            opts = ["PASS"] + ([action] if action != "PASS" else [])
        else:
            # A human may declare Hu. The operator must verify hidden hand legality.
            opts = ["PASS", "HU"]
            if remaining > 3 and len(state.get("melds", [[]] * 4)[seat]) < 5:
                opts.append("PON")
                if i != 1:
                    opts.append("KONG")
                elif d["tile_type"][-1] in "mps":
                    opts.append("CHI")
        options[str(seat)] = opts
    return dict(
        discard=d["event_id"], tile=d["tile_type"], origin=origin, options=options
    )


def resolve(state, remaining, source, choices):
    w = window(state, remaining)
    if not w or w["discard"] != source:
        raise ValueError("Responses must reference the pending discard")
    if not isinstance(choices, dict) or choices.keys() != w["options"].keys():
        raise ValueError("Collect an explicit response from every other seat")
    for k, a in choices.items():
        if a not in w["options"][k]:
            raise ValueError(f"Missing or incompatible response from seat {k}")
    hu = [int(k) for k, v in choices.items() if v == "HU"]
    triplets = [int(k) for k, v in choices.items() if v in ("PON", "KONG")]
    chi = [int(k) for k, v in choices.items() if v == "CHI"]
    if len(triplets) > 1:
        raise ValueError("Conflicting Pong or Kong declarations exceed four copies")
    if hu:
        winner = _closest(w["origin"], hu)
    elif triplets or chi:
        winner = (triplets or chi)[0]
    else:
        winner = None
    return dict(
        discard=source,
        responses=dict(choices),
        seat=winner if winner is not None else w["origin"],
        action=choices[str(winner)] if winner is not None else "PASS",
        review="local operator",
    )


def verify_result(result, event):
    if (
        event.get("source_event_id") != result["discard"]
        or event["seat"] != result["seat"]
        or event["event_type"] != EVENTS[result["action"]]
    ):
        raise ValueError(
            f"Claim priority requires {result['action']} at seat {result['seat']}. Check the visible result."
        )


def bind(state, remaining, request, record):
    if not state or state["phase"] != "awaiting_response":
        return
    result = resolve(state, remaining, request.get("discard"), request.get("responses"))
    verify_result(result, record["event"])
    record["claim_resolution"] = result
