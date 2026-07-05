"""Zone locks for workspace deconfliction (Layer 2).

The table is partitioned into five geometric lock zones: a disc at the
centre and the four quadrants around it. Every (x, y) maps to exactly one
zone. An arm must hold the lock of the zone containing its current motion
target; if the lock is taken it waits (BLOCKED) and the wait is metered,
because blocking time is a core thesis metric.

Zones are deliberately geometric rather than raster-derived: five names are
enough for mutual exclusion, and the rasters stay in charge of feasibility
(who CAN reach a point) via zones.ZoneMap.
"""

import math

import cell_config as C


def zone_of(x, y):
    """Name of the lock zone containing (x, y)."""
    if math.hypot(x, y) <= C.CENTER_RADIUS:
        return "center"
    if x >= 0:
        return "ne" if y >= 0 else "se"
    return "nw" if y >= 0 else "sw"


class ZoneLocks:
    def __init__(self):
        self.holder = {}                      # zone -> arm name
        self.acquires = 0
        self.denials = 0

    def acquire(self, zone, arm):
        """True if the arm now holds (or already held) the zone."""
        owner = self.holder.get(zone)
        if owner is None:
            self.holder[zone] = arm
            self.acquires += 1
            return True
        if owner == arm:
            return True
        self.denials += 1
        return False

    def release(self, zone, arm):
        if self.holder.get(zone) == arm:
            del self.holder[zone]

    def release_all(self, arm):
        """Free every zone the arm holds (task end, requeue, or D3)."""
        for zone in [z for z, a in self.holder.items() if a == arm]:
            del self.holder[zone]

    def held_by(self, arm):
        return [z for z, a in self.holder.items() if a == arm]
