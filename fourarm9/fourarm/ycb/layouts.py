"""Frozen validated object layouts.

Five coordinate tables, not a runtime sampler. The seeded sampler still has
an open hang and a route-existence bug, and a layout that fails validation
after twenty minutes of simulation is expensive; these are checked once,
here, and never move.

Every layout below passes the REAL ycb_scene.validate_layout and
verify_basket_capacity, and every object is completable: some capable arm
reaches it and its basket, or a valid two-arm relay exists through a pad.

WHAT A LAYOUT CAN AND CANNOT CHANGE

Basket positions plus the capability table fix WHO CAN FINISH a task, and no
arrangement of objects alters it:

    food        (-0.70, 0.50)  deliverable by ur_w, franka_n
    kitchenware ( 0.70, 0.50)  deliverable by ur_e, franka_n
    tools       (-0.70,-0.50)  deliverable by ur_w, franka_s

    ur_w      can complete 7 of 11 objects
    franka_n  can complete 5
    ur_e      can complete 2 (mug, mug2)
    franka_s  can complete 1 (power_drill)

franka_s is therefore near-idle in ANY layout: it can finish exactly one
object. Layouts can only give it relay legs, never more completions. Fixing
that needs a fourth basket or a repositioned one, which is the sixth-box
question, not a layout question.

What layouts CAN vary: which arms can pick each object, how many tasks need
a handover, how many (object, arm) pairs are reachable but not graspable
(the capability trap), and how concentrated the work is by zone and by pad.
"""

# L1: the layout every episode so far has used. Kept for continuity.
L1_DESIGNED = {
    "soup_can":    (-0.82,  0.22),
    "banana":      ( 0.05,  0.30),
    "gelatin_box": ( 0.82,  0.22),
    "meat_can":    (-0.85, -0.25),
    "mustard":     ( 0.75, -0.25),
    "mug":         ( 0.30,  0.55),
    "mug2":        ( 0.65,  0.02),
    "bowl":        (-0.30,  0.55),
    "power_drill": (-0.65, -0.02),
    "large_clamp": ( 0.40, -0.05),
    "wood_block":  (-0.15, -0.25),
}

# L2: every arm can pick. franka_s goes from 0 eligible picks to 5, so the
# cell stops behaving as three arms and a spectator.
L2_BALANCED = {
    "soup_can":    (-0.15, -0.15),
    "banana":      ( 0.65, -0.65),
    "gelatin_box": (-0.30, -0.50),
    "meat_can":    ( 0.05,  0.35),
    "mustard":     ( 0.25,  0.45),
    "mug":         ( 1.05, -0.50),
    "mug2":        (-1.10,  0.55),
    "bowl":        (-0.40, -0.05),
    "power_drill": (-0.20,  0.05),
    "large_clamp": ( 0.25, -0.50),
    "wood_block":  (-0.25,  0.30),
}

# L3: 7 of 11 tasks need a handover, against 3 in L1. Makes M6/M7 relay
# precision and recall rest on a real sample instead of n = 3.
L3_RELAY_HEAVY = {
    "soup_can":    ( 1.25, -0.60),
    "banana":      (-0.35, -0.60),
    "gelatin_box": ( 0.60,  0.10),
    "meat_can":    ( 0.05, -0.20),
    "mustard":     ( 0.60, -0.65),
    "mug":         ( 1.30,  0.65),
    "mug2":        (-1.00, -0.45),
    "bowl":        ( 0.00,  0.30),
    "power_drill": ( 0.35,  0.50),
    "large_clamp": ( 0.80, -0.10),
    "wood_block":  (-0.65,  0.10),
}

# L4: 11 (object, arm) pairs where the arm can REACH the object and cannot
# grasp it, against 7 in L1. Capability errors become maximally tempting,
# which is what makes the capability metric non-degenerate.
L4_CAPABILITY_TRAP = {
    "soup_can":    ( 0.60, -0.20),
    "banana":      (-0.05, -0.20),
    "gelatin_box": ( 1.05,  0.55),
    "meat_can":    (-0.10,  0.15),
    "mustard":     ( 1.05, -0.50),
    "mug":         ( 0.75, -0.40),
    "mug2":        ( 0.20,  0.10),
    "bowl":        (-0.45,  0.70),
    "power_drill": ( 0.50,  0.00),
    "large_clamp": (-0.55,  0.10),
    "wood_block":  (-0.35,  0.00),
}

# L5: work concentrated into few zones and routed through few pads, so zone
# locks and pad occupancy actually bind. M9 pad_wait is 0 in every episode
# recorded so far, which makes it unreportable.
L5_CONTENTION = {
    "soup_can":    (-0.25,  0.00),
    "banana":      ( 0.25,  0.55),
    "gelatin_box": (-0.30,  0.45),
    "meat_can":    ( 0.70, -0.30),
    "mustard":     ( 0.75, -0.10),
    "mug":         ( 0.65, -0.70),
    "mug2":        ( 0.40, -0.10),
    "bowl":        ( 0.05, -0.25),
    "power_drill": ( 1.10, -0.35),
    "large_clamp": ( 0.55, -0.50),
    "wood_block":  ( 0.80, -0.50),
}

LAYOUTS = {
    "designed":        L1_DESIGNED,
    "balanced":        L2_BALANCED,
    "relay_heavy":     L3_RELAY_HEAVY,
    "capability_trap": L4_CAPABILITY_TRAP,
    "contention":      L5_CONTENTION,
}

# Measured profile of each, from analysis/layout_profile.py:
#
#   layout             relay  trap  legs  ur_w ur_e fr_s fr_n
#   designed               3     7    14     4    5    0    2
#   balanced               4     5    15     5    4    5    4
#   relay_heavy            7     5    18     2    7    2    3
#   capability_trap        4    11    15     3    6    3    2
#   contention             6     8    17     2    7    2    3
#
# relay = tasks with no single capable arm reaching object and basket
# trap  = (object, arm) pairs reachable but not graspable
# legs  = task records, 11 primaries plus one extra per relay
# per-arm columns = objects that arm may PICK (capable and in its annulus)
