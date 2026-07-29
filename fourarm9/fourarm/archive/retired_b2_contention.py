"""RETIRED DESIGN (thesis Appendix H): the contention-aware rule allocator.

Extracted VERBATIM from core/control/tasks.py (lines 116-190) on
2026-07-25 when it was deleted there. It was the original "B2":
B1 plus a prefer-uncontended-spot rule. Falsified twice (see the
ledger-replay study: designed-layout contention is structural, so the
preference never separated from B1) and cut at scope lock; the
thesis B2 is the Hungarian matcher in core/decision/optimal_allocator.py
(CLI name "opt"). This file is NOT imported by anything and exists only
so the retired design stays citable. Do not wire it back in without a
new pre-registered hypothesis.

Depends on tasks.Task and the B1 helpers if ever revived; as archived
it is reference text, not a runnable module.
"""

def make_contention_aware_allocate(locks):
    """RETIRED 2026-07-25 (kept for thesis Appendix H, retired designs).
    Falsified twice and cut at scope lock; NOT wired to any CLI. The
    thesis's B2 is the Hungarian matcher in optimal_allocator.py
    (CLI name "opt"). Do not reconnect this without a new pre-registered
    hypothesis.

    Original design note: the contention-aware rule baseline. B1 with EXACTLY one added
    preference: among feasible options, take an uncontended one if any
    exists; only settle for a contended one when there is no alternative.
    It PREFERS, never waits, so it can never starve anything B1 would
    serve. It reads the same occupancy information the VLM sees in its
    state (holders + inbound reservations), which is what makes the
    three-way comparison fair.

    Pre-registered hypothesis (2026-07-20, from the ledger-replay study):
    on the designed layout B2 should equal B1 exactly, because contention
    there is structural (the nw food corridor + the opening burst) and
    feasibility leaves nothing to route around; that equality is B2's
    regression test. Its live test is seeded layouts and disruption
    profiles, where allocation freedom actually exists. If it never
    separates from B1 anywhere, that is an honest null: contention in
    this cell is geometry-dominated.
    """
    from core.cell.locks import zone_of

    def uncontended(arm, spots):
        return not any(locks.is_contended(zone_of(x, y), arm)
                       for x, y in spots)

    def allocate(task, obj_xy, idle_arms, zonemap):
        arm, target, sub = rule_based_allocate(task, obj_xy, idle_arms,
                                               zonemap)
        if arm is None:
            return arm, target, sub
        spots = [obj_xy, target]
        if uncontended(arm, spots):
            return arm, target, sub          # B1's choice is already clean
        # B1's pick is contended: is there a feasible CLEAN alternative?
        def dist(a):
            b = C.ARMS[a]["pos"]
            return math.hypot(obj_xy[0] - b[0], obj_xy[1] - b[1])
        capable = [a for a in idle_arms if C.can_grasp(a, task.obj)]
        if sub is None:                      # direct assignment
            clean = [a for a in capable if a != arm
                     and zonemap.reachable(a, *obj_xy)
                     and zonemap.reachable(a, *task.dest)
                     and uncontended(a, spots)]
            if clean:
                return min(clean, key=dist), task.dest, None
        else:                                # handover: try a cleaner pad
            d_dest = math.hypot(obj_xy[0] - task.dest[0],
                                obj_xy[1] - task.dest[1])
            for pad, spec in sorted(
                    C.EXCHANGE_PADS.items(),
                    key=lambda kv: math.hypot(kv[1]["pos"][0] - task.dest[0],
                                              kv[1]["pos"][1] - task.dest[1])):
                px, py = spec["pos"]
                if math.hypot(obj_xy[0] - px, obj_xy[1] - py) < C.PAD_SKIP_RADIUS:
                    continue
                if math.hypot(px - task.dest[0], py - task.dest[1]) >= d_dest - 0.05:
                    continue
                first = [a for a in capable
                         if zonemap.reachable(a, *obj_xy)
                         and zonemap.reachable(a, px, py)
                         and uncontended(a, [obj_xy, (px, py)])]
                second = [a for a in C.ARMS if C.can_grasp(a, task.obj)
                          and zonemap.reachable(a, px, py)
                          and zonemap.reachable(a, *task.dest)]
                second = [a for a in second if a not in first or len(first) > 1]
                if first and second:
                    return (min(first, key=dist), (px, py),
                            Task(obj=task.obj, dest=(px, py)))
        return arm, target, sub              # nothing cleaner: B1's choice
    return allocate
