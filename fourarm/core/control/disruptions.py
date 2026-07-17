"""Seeded disruption engine (D1 to D4).

Generates a deterministic event schedule from a seed and applies it to the
running scene, so every allocation method later faces identical disruptions.

  D1 spawn        parked object teleported onto the table
  D2 displace     an active object teleported elsewhere
  D3 disable_arm  one arm freezes (optionally dropping its cargo)
  D4 priority     a natural-language operator command (consumed by Layer 4)

The engine knows nothing about tasks or allocation; it emits applied events.
"""

import random
from dataclasses import dataclass, field

import torch

from core.cell import cell_config as C


@dataclass
class Event:
    t: float
    kind: str                    # spawn | displace | disable_arm | priority
    params: dict = field(default_factory=dict)
    applied: bool = False


def _table_xy(rng, margin=0.15):
    return (rng.uniform(-C.TABLE_HALF_X + margin, C.TABLE_HALF_X - margin),
            rng.uniform(-C.TABLE_HALF_Y + margin, C.TABLE_HALF_Y - margin))


def _clear_xy(rng, occupied, margin=0.15, tries=30):
    """A table position at least MIN_OBJ_SPACING from every occupied (x, y).
    Teleporting an object onto another interpenetrates, and PhysX resolves
    that by firing them apart, so spawn positions must be reject-sampled.
    Falls back to the last sample if the table is too crowded (logged)."""
    for _ in range(tries):
        x, y = _table_xy(rng, margin)
        if all((x - ox) ** 2 + (y - oy) ** 2 >= C.MIN_OBJ_SPACING ** 2
               for ox, oy in occupied):
            return x, y
    print("[disrupt] warning: no clear spawn cell found, placing anyway")
    return x, y


def make_schedule(seed, profile):
    """profile in {none, D1, D2, D3, D4, mixed}. Deterministic per seed."""
    rng = random.Random(seed)
    ev = []
    if profile in ("D1", "mixed"):
        for k in range(4):
            x, y = _table_xy(rng)
            ev.append(Event(15.0 + 8.0 * k, "spawn", {"x": x, "y": y}))
    if profile in ("D2", "mixed"):
        for k in range(2):
            x, y = _table_xy(rng)
            ev.append(Event(20.0 + 15.0 * k, "displace", {"x": x, "y": y}))
    if profile in ("D3", "mixed"):
        arm = list(C.ARMS)[seed % len(C.ARMS)]      # victim rotates with seed
        ev.append(Event(30.0, "disable_arm", {"arm": arm, "drop": True}))
    if profile in ("D4", "mixed"):
        cat = rng.choice(C.OBJECT_CATEGORIES)
        ev.append(Event(25.0, "priority",
                        {"command": f"{cat} items are now urgent"}))
    ev.sort(key=lambda e: e.t)
    return ev


class DisruptionEngine:
    def __init__(self, scene, arms, pool_names, seed, profile, device,
                 spawn_specs=None):
        self.scene = scene
        self.arms = arms
        self.device = device
        self.rng = random.Random(seed)
        self.schedule = make_schedule(seed, profile)
        self.applied_log = []
        self.parked = list(pool_names)
        self.active = []
        # Optional per-object spawn pose: name -> {"z": ..., "rot": (w,x,y,z)}.
        # Without it, the cube defaults apply. YCB objects NEED it: the old
        # hardcoded identity rotation would flatten the upright-corrected
        # assets (mustard, bowl, pitcher) back onto their sides, and the
        # cube spawn height would bury tall objects' roots in the table.
        self.spawn_specs = spawn_specs or {}

    def _teleport(self, obj_name, x, y):
        obj = self.scene[obj_name]
        s = self.spawn_specs.get(obj_name)
        z = (s["z"] if s else C.OBJECT_SPAWN_Z + 0.02)
        q = (s.get("rot") if s else None) or (1.0, 0.0, 0.0, 0.0)
        pose = torch.tensor(
            [[x, y, z, q[0], q[1], q[2], q[3]]],
            device=self.device, dtype=torch.float32,
        )
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))

    def _occupied(self):
        return [(float(self.scene[o].data.root_pos_w[0, 0]),
                 float(self.scene[o].data.root_pos_w[0, 1]))
                for o in self.active]

    def retire_object(self, name):
        """Park an object back off the table and drop it from the active set,
        so a completed object is never reconsidered for a task."""
        if name in self.active:
            self.active.remove(name)
            pose = torch.tensor([[C.PARK_POS[0], C.PARK_POS[1], C.PARK_POS[2],
                                  1.0, 0.0, 0.0, 0.0]],
                                device=self.device, dtype=torch.float32)
            self.scene[name].write_root_pose_to_sim(pose)
            self.scene[name].write_root_velocity_to_sim(
                torch.zeros((1, 6), device=self.device))
            self.parked.append(name)

    def retire_all(self):
        """Retire every active object. Used to clear the table between test
        scenarios so leftovers cannot be re-grabbed."""
        for name in list(self.active):
            self.retire_object(name)

    def activate_object(self, x=None, y=None):
        """Teleport the next parked object onto the table. With no position
        given, a clear spot away from active objects is sampled."""
        if not self.parked:
            return None
        if x is None:
            x, y = _clear_xy(self.rng, self._occupied())
        name = self.parked.pop(0)
        self._teleport(name, x, y)
        self.active.append(name)
        return name

    def populate_initial(self, n):
        return [self.activate_object() for _ in range(n)]

    def step(self, t):
        """Apply all events due at episode time t. Returns applied events."""
        fired = []
        for e in self.schedule:
            if not e.applied and e.t <= t:
                self._apply(e)
                e.applied = True
                fired.append(e)
                self.applied_log.append(e)
        return fired

    def _apply(self, e):
        if e.kind == "spawn":
            x, y = _clear_xy(self.rng, self._occupied())   # scheduled xy may
            e.params["x"], e.params["y"] = x, y            # now be occupied
            e.params["object"] = self.activate_object(x, y)
        elif e.kind == "displace":
            carried = {a._carried[0] for a in self.arms.values() if a._carried is not None}
            free = [o for o in self.active if o not in carried]
            if free:
                name = self.rng.choice(free)
                others = [(ox, oy) for o in self.active if o != name
                          for ox, oy in [(
                              float(self.scene[o].data.root_pos_w[0, 0]),
                              float(self.scene[o].data.root_pos_w[0, 1]))]]
                x, y = _clear_xy(self.rng, others)
                self._teleport(name, x, y)
                e.params["x"], e.params["y"] = x, y
                e.params["object"] = name
        elif e.kind == "disable_arm":
            self.arms[e.params["arm"]].disable(drop=e.params.get("drop", True))
        elif e.kind == "priority":
            pass                              # Layer 4 consumes the string
