"""Hu reveal with both arms at the same time: the push orders and the wait rule (2026-12-17).

Shared by the simulator (demos/dual_hu.py, jobs 545 to 550: 17 of 17 standing, 462.4 s against 585.8 s one arm after
the other) and the website's combined run (scripts/web_dual_hu.py, --two-arm-coordinator). Arm models only here:
no motors, no cameras.

1. parallel_plan: the right parks; the left pushes the block below the right's share ending at the door slot next to
   it, then the top slot; then the right sweeps the low part of its share while the left pushes only slots GAP_SLOTS
   above everything the right still has; then the left finishes the middle.
2. LeftGate: that rule at run time (the left waits, the right has priority).
3. right_may_start: the right starts once the door is down and the left has pushed the top slot (job 539: started at
   the door, the left's long move crossed the right's share and the arms blocked each other).
4. GatedPush: a hu_push.HuPush mixin that asks the gate before each push.
5. same_way_plan (operator, 2026-12-17 evening: "left arm starts from center and the right arm starts from the most
   right"): the right pushes H01 up to its share's end while the left starts just above it and goes up to H17. Both
   move the same way, so they stay about as many slots apart as the right's share is long, and the right can take
   more tiles (9 instead of 6: it stood idle for the last 76 of 172 s in run 20261217-174601). RightGate: the right
   never pushes within GAP_SLOTS of a slot the left still has to do. parallel_plan stays as the fallback.
   Switched off the same evening (SAME_WAY): the left arm, working toward its own base, left 5 of 7 tiles standing."""
import json
import time

GAP_SLOTS = 5   # job 543 gap map: pushes 5 slots apart keep 23 to 35 mm between the arms, 4 apart 1 to 12 mm


def parallel_plan(plan, models, slots):
    """Push orders for both arms at once (2026-12-17), deadlock free by construction.

    Limits found in simulation: the first push of a run of standing tiles needs a free neighbour (job 537), the
    resting right arm blocks the left at H03 to H06 (12-16, job 540), and two pushes fewer than GAP_SLOTS apart
    bring the arms within 15 mm (gap map after job 543, where the arms met in the middle and blocked each other).
    Pipeline: the right parks; the left pushes the block below the right's share, ending at the door slot next to
    it (H01..H06, door H06) and the top slot (H17), then the right sweeps up from the door over the low part of its
    share (H07..H09) while the left pushes only slots GAP_SLOTS above everything the right still has to do
    (H16..H14, enforced at run time by left_gate in run); then the left finishes the middle (H13..H10). The cut of
    the right's share is the one with the fewest pushes on the critical path. Each push is planned with the tiles that may still stand then and
    the other arm parked. Returns (orders {arm: [slots]}, door slot or None, the left's door block). Raises
    ValueError when no order plans."""
    from scripts import hu_push
    seeds, avoids = {}, {}
    for arm, model in models.items():
        poses = json.loads((gt_ws() / poses_by_arm()[arm]).read_text())
        seeds[arm] = model.q(poses["hover_test"]["raw"])
        other = models["right" if arm == "left" else "left"]
        avoids[arm] = hu_push.OtherArm(model, other, hu_push.park_raw(other))

    def plans(arm, cand, standing):
        st = set(standing)
        for k in cand:
            hu_push.plan_slot(models[arm], hu_push.slot_xy(k), seeds[arm], "free", avoid=avoids[arm],
                              room=hu_push.room_mm(k, st - {k}), lying=hu_push.lying_cols(k, st, slots))
            st.discard(k)
        return st

    def sweep(arm, block, standing, last=None, first=None):
        why = None
        for cand in hu_push.block_orders(block, standing):
            if (last and cand[-1] != last) or (first and cand[0] != first):
                continue
            try:
                return cand, plans(arm, cand, standing)
            except ValueError as exc:
                why = str(exc)
        raise ValueError(f"{arm} arm, block {block[0]} to {block[-1]}"
                         f"{' ending at ' + last if last else ''}{' starting at ' + first if first else ''}: "
                         f"no push order plans ({why or 'no such order'})")

    standing = set(slots) - set(plan["helper"])
    no = hu_push.slot_no
    right_nos = {no(k) for k in plan["right"]}
    left_blocks = hu_push.blocks_of(plan["left"])
    door_block = next((b for b in left_blocks if no(b[-1]) + 1 in right_nos), None)
    door = door_block[-1] if door_block else None
    # The right keeps the low part of its share; the left takes the rest. While the right works, the left only
    # pushes slots at least GAP_SLOTS above every slot the right still has (job 543 gap map), so the right never
    # waits for the left and the left never stands where the right is going. Pick the cut with the fewest pushes
    # on the critical path.
    reach_l = plan.get("reach", {}).get("left", {})
    R = sorted(plan["right"], key=no)
    best = None
    for c in range(len(R), 0, -1):
        mine, moved = R[:c], R[c:]
        if any(not reach_l.get(k, {}).get("ok") for k in moved):
            continue
        other = [k for k in plan["left"] if k not in (door_block or [])] + moved
        # the left pushes the top of `other` before the right starts (see run), so it is not concurrent work
        # (job 545 counted it as concurrent, kept H10 for the right and the left waited 88 s at H14)
        first_other = 1 if other else 0
        conc = [k for k in other if no(k) >= no(mine[-1]) + GAP_SLOTS and no(k) != max(map(no, other))]
        cost = len(door_block or []) + first_other + max(len(mine), len(conc)) + len(other) - first_other - len(conc)
        if best is None or cost < best[0]:
            best = (cost, mine, other)
    if best is None:
        raise ValueError("no split of the right arm's share leaves the left a reachable rest")
    _, mine, other = best
    orders = {"left": [], "right": []}
    if door_block:
        cand, standing = sweep("left", door_block, standing, last=door)
        orders["left"] += cand
    right_standing = set(standing)
    for block in hu_push.blocks_of(mine):
        cand, right_standing = sweep("right", block, right_standing)
        orders["right"] += cand
    for block in hu_push.blocks_of(other):
        # from its high end down: the slots far from the right's share first
        cand, standing = sweep("left", block, standing, first=block[-1] if hu_push.free_side(block[-1], standing) else None)
        orders["left"] += cand
    return orders, door, list(door_block or [])


# Seconds from the start to the first push, per tile, and from the last push to rest (real run 20261217-174601)
TIMES = {"left": (27.0, 11.8, 17.0), "right": (11.0, 12.7, 10.5)}


def same_way_plan(plan, models, slots):
    """Push orders for both arms moving the same way: right H01.., left from the middle up to the top, the split with
    the shortest expected run. The left's first tile stands between two others (done on the real table: H06 and H09,
    runs 20261216-213808, 20261217-114539 and -134910). Returns (orders, None, []) like parallel_plan. Raises
    ValueError when no split plans."""
    from scripts import hu_push
    no = hu_push.slot_no
    row = sorted(slots, key=no)
    if plan.get("helper"):
        raise ValueError("slots for the helper: " + ", ".join(plan["helper"]))
    if [no(k) for k in row] != list(range(no(row[0]), no(row[0]) + len(row))):
        raise ValueError("the hand has gaps")
    seeds, avoids = {}, {}
    for arm, model in models.items():
        other = models["right" if arm == "left" else "left"]
        seeds[arm] = model.q(json.loads((gt_ws() / poses_by_arm()[arm]).read_text())["hover_test"]["raw"])
        avoids[arm] = hu_push.OtherArm(model, other, hu_push.park_raw(other))
    robust = lambda arm, k: plan.get("reach", {}).get(arm, {}).get(k, {}).get("robust")

    def check(arm, k, standing):
        hu_push.plan_slot(models[arm], hu_push.slot_xy(k), seeds[arm], "free", avoid=avoids[arm],
                          room=hu_push.room_mm(k, standing - {k}), lying=hu_push.lying_cols(k, standing, slots))

    total = lambda arm, n: TIMES[arm][0] + TIMES[arm][1] * n + TIMES[arm][2]
    why = "the hand is too short"
    # at least GAP_SLOTS for the right: the arms are that far apart from the start
    for c in sorted(range(GAP_SLOTS, len(row)), key=lambda c: max(total("right", c), total("left", len(row) - c))):
        mine, others = row[:c], row[c:]
        bad = [(a, k) for a, ks in (("right", mine), ("left", others)) for k in ks if not robust(a, k)]
        if bad:
            why = f"{bad[0][1]} is not well in reach of the {bad[0][0]} arm"
            continue
        try:
            standing = set(row)
            for k in others:
                check("left", k, standing)
                standing.discard(k)
            for left_down in (set(), set(others)):       # the right's last slots: the left's tiles still stand, or lie
                standing = set(row) - left_down
                for k in mine:
                    check("right", k, standing)
                    standing.discard(k)
        except ValueError as exc:
            why = f"split after {mine[-1]}: {k}: {exc}"
            continue
        return {"left": others, "right": mine}, None, []
    raise ValueError(f"no split lets both arms go the same way ({why})")


SAME_WAY = False   # real run 20261217-194151 (operator: "there are some failure"): with the left going H10 up to H17,
                   # 5 of its 7 pushes left the tile standing or leaning. Going up, only the left's fixed finger fits
                   # beside the standing tiles (H10 to H15). Going down it pushes with the moving finger: 16 of 16
                   # flat (17:46 and 20:41). Why the fixed finger fails on the left and not on the right is open.


def both_plan(plan, models, slots):
    """(orders, door, door block, note): parallel_plan (each arm from its own end toward the middle); same_way_plan
    only while SAME_WAY is set, with parallel_plan as its fallback (note: why)."""
    if not SAME_WAY:
        return (*parallel_plan(plan, models, slots), None)
    try:
        return (*same_way_plan(plan, models, slots), None)
    except ValueError as exc:
        return (*parallel_plan(plan, models, slots), str(exc))


def same_way(orders):
    """True when the left starts next to the right's share and moves away from it (RightGate's case)."""
    from scripts.hu_push import slot_no as no
    l, r = [no(k) for k in orders["left"]], [no(k) for k in orders["right"]]
    return bool(l and r) and l == sorted(l) and r == sorted(r) and l[0] > r[-1]


def gt_ws():
    import scripts.grasp_tile as gt
    return gt.WS


def poses_by_arm():
    import scripts.grasp_tile as gt
    return gt.POSES_BY_ARM


def done_of(job):
    """Slots a hu run has dealt with: pushed, skipped, or (dry run) visited above."""
    return set(job.pushed) | set(job.skipped) | set(getattr(job, "dry_down", ()) or ())


def next_left(orders, door_block):
    """The left's first push after its door block (the top slot), or None."""
    return orders["left"][len(door_block)] if len(orders["left"]) > len(door_block) else None


def right_may_start(orders, door, door_block, left_pushed, left_finished):
    if door is None:              # one arm at each end: both start together (2026-12-17, the right had waited for H17)
        return True
    nl = next_left(orders, door_block)
    return (door is None or door in left_pushed) and (nl is None or nl in left_pushed or left_finished)


class LeftGate:
    """gate(slot) for the left arm's pushes: returns when slot is GAP_SLOTS above every slot the right still has to
    push (at once before the right has started). Waits idle in the coordinator, so it holds nobody back. halt: the
    exception class to raise when everything was stopped."""

    mine, other = "left", "right"     # the arm that waits, the arm it waits for

    def __init__(self, orders, co, halt, gap=None, door_block=()):
        self.orders, self.co, self.halt = orders, co, halt
        self.gap = GAP_SLOTS if gap is None else gap
        self.right = None             # the right arm's hu run, once started
        self.left = None              # the left arm's hu run: its own stop ends a wait too
        # the left's door block and top slot are pushed before the right starts (it stands parked then); every
        # other left push waits for the rule, also while the right's run is still being started (a unit test
        # with fast fake runs: the left passed H13 before the right had started)
        nl = next_left(orders, list(door_block))
        self.free = set(door_block) | ({nl} if nl else set())

    def right_to_do(self):
        """What the other arm still has to push."""
        r = getattr(self, self.other)
        if r is None:
            return list(self.orders[self.other])
        if r.finished and r.completed:
            return []                 # a halted right run still stands where its slots are: they stay to do
        done = done_of(r)
        return [k for k in self.orders[self.other] if k not in done]

    def ok(self, k):
        from scripts.hu_push import slot_no as no
        if k in self.free:            # job 544: gating the door block too left both arms waiting for each other
            return True
        todo = self.right_to_do()
        return not todo or no(k) >= max(no(x) for x in todo) + self.gap

    TEMPS_EVERY_S = 10.0

    def __call__(self, k):
        """Wait (idle in the coordinator) until the left may push k. The arm holds torque on meanwhile, so the
        grasp gate's own rules apply here too: motor temperatures every TEMPS_EVERY_S (read outside the
        coordinator lock, so the right arm is not held up by a serial read), and at most grasp_tile.HOLD_LIMIT_S
        at a stretched out pose (AutoReturn: the left returns to rest and the combined run stops both)."""
        import scripts.grasp_tile as gt
        co, left, arm, other = self.co, getattr(self, self.mine), self.mine, self.other
        with co.cv:
            if self.ok(k):
                return
            co.log("gate_wait", arm=arm, slot=k, other_to_do=self.right_to_do())
            co.state[arm] = "idle"
            co.cv.notify_all()
        t0 = last_temp = time.monotonic()
        while True:
            with co.cv:
                if self.ok(k):
                    co.activate(arm)
                    co.log("gate_go", arm=arm, slot=k)
                    return
                if co.stopped is not None:
                    raise self.halt(f"the {co.stopped[0]} arm stopped; the {arm} holds where it is")
                if left is not None and getattr(left, "stop_requested", False):
                    raise self.halt(f"stop pressed while the {arm} waited for the {other} arm")
                co.cv.wait(timeout=0.5)
            if left is None or not getattr(left, "torque_on", False):
                continue
            now = time.monotonic()
            if getattr(left, "extended", False) and now - t0 > gt.HOLD_LIMIT_S:
                raise gt.AutoReturn(f"waited {gt.HOLD_LIMIT_S} s for the {other} arm at a stretched-out pose")
            if now - last_temp > self.TEMPS_EVERY_S:
                last_temp = now
                left.check_temps()        # AutoReturn at the temperature limit, as in every gate


class RightGate(LeftGate):
    """gate(slot) for the right arm in a same_way_plan: returns when everything the left still has to push is at least
    GAP_SLOTS above slot. The left never waits, so nobody can wait for each other."""
    mine, other = "right", "left"

    def __init__(self, orders, co, halt, gap=None):
        super().__init__(orders, co, halt, gap)
        self.free = set()

    def ok(self, k):
        from scripts.hu_push import slot_no as no
        todo = self.right_to_do()
        return not todo or no(k) <= min(no(x) for x in todo) - self.gap


class GatedPush:
    """Mixin for hu_push.HuPush: gate(slot) before each push (gate_fn None: no gate)."""
    gate_fn = None
    other_run = None        # the other arm's hu run: the tiles it has pushed lie in front of this arm too

    def push_slot(self, n, k, plan, dry):
        if self.gate_fn is not None:
            self.gate_fn(k)
        if self.other_run is not None:
            self.down = self.down | set(self.other_run.pushed)
        return super().push_slot(n, k, plan, dry)
