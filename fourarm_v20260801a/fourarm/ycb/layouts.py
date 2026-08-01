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


# L6: the DECISION-RICH layout (2026-07-29). Designed against
# analysis/layout_audit.py rather than by hand, and it hits the cell's
# structural ceiling: all four objects that CAN have two feasible arms do,
# median cost spread 213 ticks (above the ~160-tick makespan noise), and 12
# static traps.
#
# Why only four objects have a choice, and no layout can do better: an arm
# must reach the BASKET as well as the object. food is reachable only by
# ur_w and franka_n, kitchenware only by ur_e and franka_n, tools only by
# ur_w and franka_s. Cross that with the grasp table and seven of eleven
# objects are single-arm wherever they are placed. Raising that ceiling is
# a basket question, not a layout question.
#
# The trap structure is deliberate and follows from the timing model: a
# Franka's fixed per-leg cost (335.8 ticks) alone exceeds a UR's typical
# whole-task cost, so where both are feasible the UR is ALWAYS cheaper. A
# cost-minimising allocator therefore always spends ur_w, which is also the
# only arm that can finish meat_can, large_clamp and wood_block. Choosing
# the slower Franka to preserve ur_w is the scarcity judgement under study.
L6_DECISION_RICH = {
    "soup_can":    ( 0.10, -0.20),
    "banana":      ( 0.55,  0.10),
    "gelatin_box": (-0.40,  0.00),
    "meat_can":    (-0.65, -0.15),
    "mustard":     (-0.20,  0.25),
    "mug":         ( 0.85, -0.25),
    "mug2":        ( 0.30,  0.50),
    "bowl":        (-0.30,  0.45),
    "power_drill": ( 0.10,  0.20),
    "large_clamp": (-0.25, -0.45),
    "wood_block":  (-1.05, -0.35),
}


# L7: the ABUNDANT-CHOICE layout (2026-07-29). Uses its own cast (see
# LAYOUT_CASTS below) rather than registry order, because the objects with
# two completing arms had to be duplicated to build it.
#
# Mean feasible arms per object 1.80 against a structural ceiling of 2.00,
# and 8 of 10 tasks carry a genuine choice, versus 4 of 11 in L6 and 0 of 11
# in the designed layout. Median cost spread 324 ticks, twice the makespan
# noise floor.
#
# Why 2.00 is the ceiling and 1.80 is what this cast can reach: each basket
# is reachable by exactly two arms (food by ur_w and franka_n, kitchenware
# by ur_e and franka_n, tools by ur_w and franka_s), so no object can ever
# have more than two completing arms without moving a basket. The two mugs
# are ur_e-only and are in the cast deliberately: ur_e can deliver ONLY to
# the kitchenware basket, and the registry has no small non-delicate
# kitchenware asset, so a cast without them would silently reduce this to a
# three-arm cell.
#
# Purpose: the regime where allocation choice is abundant and arms are busy.
# Built to test whether availability, rather than capability, becomes the
# binding constraint once capability stops being one, which is the open
# question the buffer measurement could not answer on choice-poor layouts.
L7_ABUNDANT = {
    "soup_can":     (-0.35, -0.10),
    "soup_can2":    (-0.15, -0.20),
    "gelatin_box":  (-0.20,  0.05),
    "gelatin_box2": (-0.50,  0.05),
    "mustard":      (-0.70,  0.15),
    "power_drill":  (-0.35, -0.60),
    "power_drill2": (-0.70, -0.15),
    "power_drill3": (-0.25, -0.40),
    "mug":          ( 1.05,  0.55),
    "mug2":         ( 0.25, -0.55),
}

LAYOUTS = {
    "abundant":        L7_ABUNDANT,
    "decision_rich": L6_DECISION_RICH,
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

# ---------------------------------------------------------------------------
# Optional per-layout CASTS (2026-07-29).
#
# The runner normally casts list(YCB)[:--objects], i.e. registry order. A
# layout listed here overrides that with its own object set, which is what
# lets the abundant layout use the duplicate entries appended at the end of
# the registry. Layouts absent from this dict behave exactly as before, so
# every existing layout is untouched.
# ---------------------------------------------------------------------------
LAYOUT_CASTS = {
    "abundant": [
        # 8 objects TWO arms can complete (choice), 2 that keep ur_e busy.
        # ur_e can deliver only to the kitchenware basket, so a cast with no
        # kitchenware would silently turn this into a three-arm cell.
        "soup_can", "soup_can2", "gelatin_box", "gelatin_box2",   # food, 2 arms
        "mustard",                                                # food, 2 arms
        "power_drill", "power_drill2", "power_drill3",            # tools, 2 arms
        "mug", "mug2",                                            # kitchenware, ur_e
    ],
}


def cast_for(layout, default_cast):
    """Objects this layout spawns. Falls back to registry order."""
    return LAYOUT_CASTS.get(layout, default_cast)
