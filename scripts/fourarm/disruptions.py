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

import cell_config as C


@dataclass
class Event:
    t: float
    kind: str                    # spawn | displace | disable_arm | priority
    params: dict = field(default_factory=dict)
    applied: bool = False


def _table_xy(rng, margin=0.15):
    return (rng.uniform(-C.TABLE_HALF_X + margin, C.TABLE_HALF_X - margin),
            rng.uniform(-C.TABLE_HALF_Y + margin, C.TABLE_HALF_Y - margin))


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
    def __init__(self, scene, arms, pool_names, seed, profile, device):
        self.scene = scene
        self.arms = arms
        self.device = device
        self.rng = random.Random(seed)
        self.schedule = make_schedule(seed, profile)
        self.applied_log = []
        self.parked = list(pool_names)
        self.active = []

    def _teleport(self, obj_name, x, y):
        obj = self.scene[obj_name]
        pose = torch.tensor(
            [[x, y, C.OBJECT_SPAWN_Z + 0.02, 1.0, 0.0, 0.0, 0.0]],
            device=self.device, dtype=torch.float32,
        )
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))

    def activate_object(self, x, y):
        """Teleport the next parked object onto the table. Returns its name."""
        if not self.parked:
            return None
        name = self.parked.pop(0)
        self._teleport(name, x, y)
        self.active.append(name)
        return name

    def populate_initial(self, n):
        return [self.activate_object(*_table_xy(self.rng)) for _ in range(n)]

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
            e.params["object"] = self.activate_object(e.params["x"], e.params["y"])
        elif e.kind == "displace":
            carried = {a._carried[0] for a in self.arms.values() if a._carried is not None}
            free = [o for o in self.active if o not in carried]
            if free:
                name = self.rng.choice(free)
                self._teleport(name, e.params["x"], e.params["y"])
                e.params["object"] = name
        elif e.kind == "disable_arm":
            self.arms[e.params["arm"]].disable(drop=e.params.get("drop", True))
        elif e.kind == "priority":
            pass                              # Layer 4 consumes the string
