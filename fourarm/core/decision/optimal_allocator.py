"""Optimal-assignment allocator: the solver upper bound.

Drops into the same slot as rule_based_allocate and VLMAllocator. Instead
of assigning tasks one at a time in pool order (greedy), it looks at ALL
idle arms and ALL ready tasks together and picks the pairing with the
smallest total base-to-object distance (the MiniSum objective).

Why this exists: the greedy rule and the sequential VLM protocol share a
documented weakness (Gerkey & Mataric 2002): the order tasks are offered
can waste arms, e.g. both URs taken by tasks a Franka could do, leaving a
UR-only task stranded. Joint matching cannot make that mistake within a
round. Running this allocator on the same seeds gives the performance
ceiling: rule-to-optimal is the cost of greed; VLM-to-optimal is what the
model leaves on the table.

What it deliberately does NOT do:
- No semantics: sorting tasks (dest=None) get their destination from the
  oracle resolver, same as the rule fallback. The gap the VLM closes on
  semantic tasks is measured against THAT, not against magic.
- No scheduling: it matches idle arms to tasks NOW (instantaneous
  assignment). It cannot decide to wait for a busy arm.
- No handover invention: a task no arm can do directly is delegated to
  the rule, which knows how to route via a pad.

With at most four arms the matching is found by trying every possible
pairing (at most a few hundred), so there is no solver dependency and
the result is exactly optimal, not approximate.
"""

import itertools
import math

from core.cell import cell_config as C
from core.control.tasks import rule_based_allocate


def _dist(arm, xy):
    b = C.ARMS[arm]["pos"]
    return math.hypot(xy[0] - b[0], xy[1] - b[1])


def best_matching(arms, tasks, feasible, cost):
    """Exhaustive optimal matching. arms and tasks are lists; feasible
    and cost are dicts keyed by (arm, task_id). Returns {task_id: arm}
    for the pairing that assigns as many tasks as possible, and among
    those, has the smallest total cost."""
    best, best_key = {}, (0, 0.0)
    k = min(len(arms), len(tasks))
    for task_subset in itertools.permutations(tasks, k):
        for arm_subset in itertools.permutations(arms, k):
            pairs = [(a, t) for a, t in zip(arm_subset, task_subset)
                     if feasible.get((a, t.id), False)]
            n = len(pairs)
            total = sum(cost[(a, t.id)] for a, t in pairs)
            if (n, -total) > (best_key[0], -best_key[1]):
                best_key = (n, total)
                best = {t.id: a for a, t in pairs}
    return best


class OptimalAllocator:
    """Callable with the rule_based_allocate signature. Computes one
    joint matching per state change (same signature gate as the VLM
    allocator) and answers the coordinator's per-task loop from it."""

    def __init__(self, coord_ref, dest_resolver=None):
        self.coord_ref = coord_ref        # callable returning the Coordinator
        self.dest_resolver = dest_resolver  # task -> (x, y), the oracle
        self._sig = None
        self._plan = {}                   # task_id -> arm

    def _replan(self, coord, zonemap):
        done_ids = {t.id for t in coord.pool if t.done}
        ready = [t for t in coord.pool
                 if not t.done and not t.failed and not t.claimed
                 and (t.waiting_on is None or t.waiting_on in done_ids)]
        idle = [n for n, ag in coord.agents.items()
                if ag.state == "IDLE" and not ag.arm.disabled]

        feasible, cost = {}, {}
        for t in ready:
            if t.dest is None and self.dest_resolver is not None:
                t.dest = self.dest_resolver(t)
            p = coord.cell.scene[t.obj].data.root_pos_w[0]
            oxy = (float(p[0]), float(p[1]))
            for a in idle:
                ok = (t.dest is not None
                      and C.can_grasp(a, t.obj)
                      and zonemap.reachable(a, *oxy)
                      and zonemap.reachable(a, *t.dest))
                feasible[(a, t.id)] = ok
                cost[(a, t.id)] = _dist(a, oxy)
        self._plan = best_matching(idle, ready, feasible, cost)

    def __call__(self, task, obj_xy, idle_arms, zonemap):
        coord = self.coord_ref()
        done_ids = {t.id for t in coord.pool if t.done}
        ready_ids = frozenset(
            t.id for t in coord.pool
            if not t.done and not t.failed and not t.claimed
            and (t.waiting_on is None or t.waiting_on in done_ids))
        idle = frozenset(n for n, ag in coord.agents.items()
                         if ag.state == "IDLE" and not ag.arm.disabled)
        sig = (idle, ready_ids)
        if sig != self._sig:
            self._sig = sig
            self._replan(coord, zonemap)

        arm = self._plan.get(task.id)
        if arm is not None and arm in idle_arms:
            del self._plan[task.id]         # consumed
            return arm, task.dest, None

        # Not in the matching. If NO arm (idle or busy) can ever do this
        # task directly, delegate to the rule, which can build a handover.
        # Otherwise offer nothing: the right arm is just busy, so wait.
        if task.dest is not None:
            direct_ever = any(
                C.can_grasp(a, task.obj)
                and zonemap.reachable(a, *obj_xy)
                and zonemap.reachable(a, *task.dest)
                for a in C.ARMS)
            if not direct_ever:
                return rule_based_allocate(task, obj_xy, idle_arms, zonemap)
        return None, None, None
