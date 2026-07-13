"""Layer 2: tasks, per-arm state machines, allocation, coordination.

A Task is "move object O to destination (x, y)". The pick position is never
stored; it is read live from the simulator when an arm claims the task, so
displaced or dropped objects are handled for free.

Handovers are not a special mechanism. If no single arm reaches both the
object and the destination, the allocator creates a subtask that moves the
object to an exchange pad reachable from both sides, and parks the original
task until the subtask completes. Once the object sits on the pad, the
original task becomes ordinarily feasible for the second arm.

ArmAgent is a small state machine over the Layer 1 Arm:
  IDLE -> (claim) -> TO_PICK -> DESCEND -> ATTACH -> LIFT
       -> TO_PLACE -> LOWER -> RELEASE -> RETREAT -> IDLE
with BLOCKED (waiting on a zone lock, metered) reachable before any motion
into a zone, and D3-disabled arms drained by the coordinator.

The Coordinator owns the task pool, the allocator, the locks, and the
metrics. The allocator here is the RULE-BASED BASELINE; Layer 4 swaps in the
MLLM behind the same allocate() signature.
"""

from dataclasses import dataclass, field
import itertools
import math

import cell_config as C
from locks import ZoneLocks, zone_of

_ids = itertools.count()


@dataclass
class Task:
    obj: str                            # scene object name
    dest: tuple | None                  # (x, y), or None: allocator chooses the basket
    id: int = field(default_factory=lambda: next(_ids))
    waiting_on: int | None = None       # parked until this task id completes
    claimed: bool = False               # currently executed by some arm
    done: bool = False
    attempts: int = 0                   # aborts so far
    failed: bool = False                # gave up after MAX_TASK_ATTEMPTS
    # provenance and lifecycle (episode logger / results tables)
    dest_by: str | None = None          # 'given' | 'model' | 'oracle'
    submit_tick: int | None = None
    claim_tick: int | None = None       # first claim only
    done_tick: int | None = None


# ---------------------------------------------------------------------------
# Rule-based allocator (the baseline; the MLLM replaces exactly this).
# ---------------------------------------------------------------------------

def rule_based_allocate(task, obj_xy, idle_arms, zonemap):
    if task.dest is None:
        return None, None, None         # cannot place without a destination
    """Return (arm_name, target_xy, subtask_or_None).

    Direct if some idle arm reaches both object and destination (nearest
    base wins). Otherwise route via the best exchange pad an idle arm can
    reach from the object side, emitting a subtask to that pad.
    """
    def dist(arm, xy):
        b = C.ARMS[arm]["pos"]
        return math.hypot(xy[0] - b[0], xy[1] - b[1])

    capable = [a for a in idle_arms if C.can_grasp(a, task.obj)]
    direct = [a for a in capable
              if zonemap.reachable(a, *obj_xy) and zonemap.reachable(a, *task.dest)]
    if direct:
        return min(direct, key=lambda a: dist(a, obj_xy)), task.dest, None

    # Handover: pad must be reachable by a feasible first arm AND by some arm
    # (idle or not) that also reaches the destination.
    for pad, spec in C.EXCHANGE_PADS.items():
        px, py = spec["pos"]
        if math.hypot(obj_xy[0] - px, obj_xy[1] - py) < C.PAD_SKIP_RADIUS:
            continue                   # object is already on this pad
        first = [a for a in capable
                 if zonemap.reachable(a, *obj_xy) and zonemap.reachable(a, px, py)]
        second = [a for a in C.ARMS if C.can_grasp(a, task.obj)
                  and zonemap.reachable(a, px, py) and zonemap.reachable(a, *task.dest)]
        second = [a for a in second if a not in first or len(first) > 1]
        if first and second:
            sub = Task(obj=task.obj, dest=(px, py))
            return min(first, key=lambda a: dist(a, obj_xy)), (px, py), sub
    return None, None, None


# ---------------------------------------------------------------------------
# Per-arm state machine.
# ---------------------------------------------------------------------------

class ArmAgent:
    def __init__(self, arm, scene, locks, metrics, coord=None):
        self.arm = arm
        self.scene = scene
        self.locks = locks
        self.m = metrics
        self.coord = coord          # backref, for object retirement on completion
        self.state = "IDLE"
        self.task = None
        self.target = None                # this leg's place target (x, y)
        self._timer = 0
        self._blocked = 0

    # ------------------------------------------------------------- claims --
    def claim(self, task, target):
        task.claimed = True
        if task.claim_tick is None:
            task.claim_tick = self.m.makespan_ticks
        self.task = task
        self.target = target
        self.state = "TO_PICK"
        self._timer = 0

    def obj_xy(self):
        p = self.scene[self.task.obj].data.root_pos_w[0]
        return float(p[0]), float(p[1]), float(p[2])

    # --------------------------------------------------------------- tick --
    def tick(self):
        if self.state == "IDLE" or self.arm.disabled:
            return
        self._timer += 1
        handler = getattr(self, "_" + self.state.lower())
        handler()
        if self._timer > C.STEP_TIMEOUT_TICKS + C.LOCK_TIMEOUT_TICKS:
            self.abort()                   # safety net: never hang forever

    def _need(self, zone):
        """Acquire the zone or count a blocked tick. True when held."""
        if self.locks.acquire(zone, self.arm.name):
            self._blocked = 0
            return True
        self.m.blocked[self.arm.name] += 1
        self._blocked += 1
        if self._blocked > C.LOCK_TIMEOUT_TICKS:
            self.abort()
        return False

    def _arrived(self):
        """Strict arrival, or stall acceptance: the position-only solver
        leaves a small residual at some poses (about 0.07 m was measured at
        the table centre), so after STALL_ACCEPT_TICKS in one state a goal
        within LOOSE_TOL counts as reached. A cube released 8 cm off target
        still satisfies every downstream tolerance."""
        e = self.arm.error()
        if e is None:
            return False
        if e < C.REACH_TOL:
            return True
        return self._timer > C.STALL_ACCEPT_TICKS and e < C.LOOSE_TOL

    # states ------------------------------------------------------------
    def _to_pick(self):
        ox, oy, _ = self.obj_xy()
        if not self._need(zone_of(ox, oy)):
            return
        self.arm.set_goal(ox, oy, C.HOVER_Z)
        if self._arrived():
            self.arm.clear_goal()
            self.state, self._timer = "DESCEND", 0

    def _descend(self):
        ox, oy, oz = self.obj_xy()
        self.arm.set_goal(ox, oy, oz + C.HANG)
        if self._arrived():
            self.arm.clear_goal()
            self.state, self._timer = "ATTACH", 0

    def _attach(self):
        if self.arm.attach(self.task.obj):
            self.state, self._timer = "LIFT", 0
        else:
            self.abort()                   # e.g. object displaced mid-descend

    def _lift(self):
        x, y, _ = self.obj_xy()
        self.arm.set_goal(x, y, C.HOVER_Z)
        if self._arrived():
            self.arm.clear_goal()
            self.locks.release(zone_of(x, y), self.arm.name)
            self.state, self._timer = "TO_PLACE", 0

    def _to_place(self):
        tx, ty = self.target
        if not self._need(zone_of(tx, ty)):
            return
        self.arm.set_goal(tx, ty, C.HOVER_Z)
        if self._arrived():
            self.arm.clear_goal()
            self.state, self._timer = "LOWER", 0

    def _rest_z(self):
        """The carried object's true resting ROOT height on the table,
        from OBJECT_SPECS (measured for YCB objects; the default equals
        the cube's half-height, so cube behaviour is unchanged)."""
        spec = C.OBJECT_SPECS.get(self.task.obj, C.OBJECT_SPECS["_default"])
        return C.TABLE_H + spec.get("rest_z",
                                    C.OBJECT_SPAWN_Z - C.TABLE_H)

    def _lower(self):
        tx, ty = self.target
        rz = self._rest_z()
        self.arm.set_goal(tx, ty, rz + C.HANG + C.PLACE_CLEARANCE)
        if self._arrived():
            self.arm.clear_goal()
            self.arm.detach(place_xy=self.target,     # kinematic set-down
                            place_z=rz + 0.003)       # at the TRUE height
            self.state, self._timer = "RELEASE", 0

    def _release(self):
        if self._timer >= C.DWELL_TICKS:   # let the object settle
            self.state, self._timer = "RETREAT", 0
            tx, ty = self.target
            self.arm.set_goal(tx, ty, C.HOVER_Z)

    def _retreat(self):
        if self._arrived():
            self.arm.clear_goal()
            hx, hy = C.HOME_XY[self.arm.name]
            self.arm.set_goal(hx, hy, C.HOVER_Z)
            self.state, self._timer = "GO_HOME", 0

    def _go_home(self):
        """Locks are held until the body is physically clear of the shared
        space; releasing on task completion caused arms parked over the
        centre to be hit by the next lock holder."""
        if self._arrived():
            self.arm.clear_goal()
            self.locks.release_all(self.arm.name)
            if self.task is not None:
                self.task.done = True
                self.task.done_tick = self.m.makespan_ticks
                self.m.completed[self.arm.name] += 1
                self.task = None
            self.arm.tuck()
            self.state = "IDLE"

    # ------------------------------------------------------------- aborts --
    def abort(self):
        """Return the task to the pool (clear its claimed flag) and retreat
        home. Held locks travel home with the arm and are released there, so
        an aborting arm never becomes a surprise obstacle inside a zone it
        nominally freed. A disabled arm cannot move, so it releases
        immediately; being an obstacle is exactly what D3 is meant to test."""
        err = self.arm.error()
        print(f"[coord] abort: arm={self.arm.name} "
              f"task={self.task.id if self.task else None} "
              f"obj={self.task.obj if self.task else None} "
              f"state={self.state} timer={self._timer} "
              f"err={f'{err:.3f}' if err is not None else 'n/a'}", flush=True)
        self.arm.detach()
        self.arm.clear_goal()
        if self.task is not None:
            self.task.claimed = False
            self.task.attempts += 1
            if self.task.attempts >= C.MAX_TASK_ATTEMPTS:
                self.task.failed = True
                print(f"[coord] task {self.task.id} FAILED after "
                      f"{self.task.attempts} attempts", flush=True)
            self.m.requeued += 1
            self.task = None
        if self.arm.disabled:
            self.locks.release_all(self.arm.name)
            self.state = "IDLE"
        else:
            hx, hy = C.HOME_XY[self.arm.name]
            self.arm.set_goal(hx, hy, C.HOVER_Z)
            self.state, self._timer = "GO_HOME", 0


# ---------------------------------------------------------------------------
# Coordinator.
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    blocked: dict = field(default_factory=dict)     # arm -> blocked ticks
    completed: dict = field(default_factory=dict)   # arm -> legs completed
    requeued: int = 0
    makespan_ticks: int = 0


class Coordinator:
    """Owns the pool, allocator, locks, and metrics. Call tick() every
    cell.tick(); pending() tells you when everything is done."""

    def __init__(self, cell, zonemap, allocate=rule_based_allocate, engine=None):
        self.cell = cell
        self.zonemap = zonemap
        self.allocate = allocate
        self.engine = engine        # optional: retire completed objects
        self.locks = ZoneLocks()
        self.m = Metrics(blocked={n: 0 for n in cell.arms},
                         completed={n: 0 for n in cell.arms})
        self.agents = {n: ArmAgent(a, cell.scene, self.locks, self.m, coord=self)
                       for n, a in cell.arms.items()}
        self.pool: list[Task] = []
        self._assign_round = 0        # bumped each tick; VLM allocator keys on it
        self._warned: set[int] = set()

    def submit(self, obj, dest):
        t = Task(obj=obj, dest=dest)
        t.submit_tick = self.m.makespan_ticks
        if dest is not None:
            t.dest_by = "given"
        self.pool.append(t)
        return t

    def _drain_disabled(self):
        for name, agent in self.agents.items():
            if agent.arm.disabled and agent.task is not None:
                agent.abort()              # unclaims; the pool still has it

    def _assign(self):
        idle = [n for n, ag in self.agents.items()
                if ag.state == "IDLE" and not ag.arm.disabled]
        if not idle:
            return
        done_ids = {t.id for t in self.pool if t.done}
        failed_ids = {t.id for t in self.pool if t.failed}
        for task in list(self.pool):
            if task.done or task.claimed or task.failed:
                continue
            if task.waiting_on is not None:
                if task.waiting_on in failed_ids:
                    # The handover leg this task was waiting for has FAILED.
                    # Without this, the parent waits forever on a task that
                    # can never complete and the episode never terminates
                    # (observed: clamp parent hung 20000+ ticks after its
                    # pad leg failed). Propagate the failure loudly.
                    task.failed = True
                    task.waiting_on = None
                    print(f"[coord] task {task.id} FAILED: its handover leg "
                          f"failed", flush=True)
                    continue
                if task.waiting_on not in done_ids:
                    continue
                # Predecessor finished: clear the dependency so this is an
                # ordinary queued task again. Leaving it set made the state
                # builder label it 'waiting' (so the model correctly refused
                # to assign it) and made the Layer 4 validator reject it as
                # 'already being handled', so a post-handover parent could
                # never be assigned in vlm mode and the run stalled forever.
                task.waiting_on = None
            ox, oy, _ = (lambda p: (float(p[0]), float(p[1]), float(p[2])))(
                self.cell.scene[task.obj].data.root_pos_w[0])
            arm, target, sub = self.allocate(task, (ox, oy), idle, self.zonemap)
            if arm is None:
                if task.id not in self._warned:
                    self._warned.add(task.id)
                    can_obj = [a for a in C.ARMS
                               if self.zonemap.reachable(a, ox, oy)]
                    can_dst = ([a for a in C.ARMS
                                if self.zonemap.reachable(a, *task.dest)]
                               if task.dest is not None else "unassigned")
                    print(f"[coord] task {task.id} not allocatable now: "
                          f"obj({ox:.2f},{oy:.2f}) reachable by {can_obj}, "
                          f"dest{task.dest} reachable by {can_dst}, "
                          f"idle={idle}", flush=True)
                continue
            if sub is not None:            # handover: run the pad leg first
                task.waiting_on = sub.id
                sub.submit_tick = self.m.makespan_ticks
                if sub.dest_by is None:
                    sub.dest_by = "rule"   # pad picked by the rule's search
                self.pool.append(sub)
                self.agents[arm].claim(sub, sub.dest)
            else:
                self.agents[arm].claim(task, target)   # stays in pool, claimed
            idle.remove(arm)
            if not idle:
                return

    def tick(self):
        self._assign_round += 1
        self._drain_disabled()
        self._assign()
        for agent in self.agents.values():
            agent.tick()
        self.m.makespan_ticks += 1

    def pending(self):
        busy = any(ag.task is not None for ag in self.agents.values())
        queued = any(not t.done and not t.failed for t in self.pool)
        return busy or queued
