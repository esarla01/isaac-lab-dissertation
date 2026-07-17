"""Central configuration for the four-arm cell.

The two arm types are exactly the two robots supported by Isaac Lab's
official differential-IK tutorial (run_diff_ik.py --robot franka_panda|ur10),
so every controller detail can be checked against real documentation.

Quaternions are (w, x, y, z). World origin at the table centre, z up.
"""

# ------------------------------------------------------------------ table --
TABLE_H = 0.75
TABLE_TOP = (2.8, 1.6, 0.05)          # x, y, thickness
TABLE_HALF_X = TABLE_TOP[0] / 2
TABLE_HALF_Y = TABLE_TOP[1] / 2

# ------------------------------------------------------------------- arms --
# URs (long reach) on the long x edges, Frankas on the short y edges, all
# facing inward, so every arm reaches the table centre.
_R2 = 0.70710678
ARMS = {
    "ur_w":     {"type": "ur10",   "pos": (-1.15, 0.0, TABLE_H), "rot": (1.0, 0.0, 0.0, 0.0)},
    "ur_e":     {"type": "ur10",   "pos": (1.15, 0.0, TABLE_H),  "rot": (0.0, 0.0, 0.0, 1.0)},
    "franka_s": {"type": "franka", "pos": (0.0, -0.60, TABLE_H), "rot": (_R2, 0.0, 0.0, _R2)},
    "franka_n": {"type": "franka", "pos": (0.0, 0.60, TABLE_H),  "rot": (_R2, 0.0, 0.0, -_R2)},
}

# Joint and end-effector names exactly as in the tutorial's two variants.
ARM_TYPES = {
    # max_grasp_m: largest graspable object dimension; payload_kg: max mass.
    # Modelled on real hardware (Franka hand ~8 cm opening, 3 kg payload;
    # UR10 with a large industrial gripper ~14 cm, 10 kg). Enforced in
    # attach(), the allocator filter, and the Layer 4 validator, exactly
    # like reachability.
    "franka": {"joint_names": ["panda_joint.*"], "ee_body": "panda_hand",
               "reach": 0.855, "max_grasp_m": 0.08, "payload_kg": 3.0,
               "delicate_ok": True, "hover_z": TABLE_H + 0.25},
    "ur10":   {"joint_names": [".*"],            "ee_body": "ee_link",
               "reach": 1.30,  "max_grasp_m": 0.14, "payload_kg": 10.0,
               "delicate_ok": False, "hover_z": TABLE_H + 0.30},
}


def can_grasp(arm_name, obj_name):
    """Capability check: object size and mass within the arm's limits, and
    delicate objects (force-controlled grasp required) only for arms with
    delicate_ok. Objects missing from OBJECT_SPECS use the default (small
    cube); missing 'delicate' defaults to False, so every existing object
    and every cube behaves exactly as before."""
    t = ARM_TYPES[ARMS[arm_name]["type"]]
    spec = OBJECT_SPECS.get(obj_name, OBJECT_SPECS["_default"])
    if spec.get("delicate", False) and not t["delicate_ok"]:
        return False
    return spec["grasp_m"] <= t["max_grasp_m"] and spec["mass_kg"] <= t["payload_kg"]

# Compact elbow-up rest stance for the URs (set as their default joint state
# in the scene config; low gravity torque, tool above the base).
UR_READY_JOINT_POS = {
    "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.57, "elbow_joint": 1.57,
    "wrist_1_joint": -1.57, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0,
}

# Idle tuck stances, commanded in joint space once an arm has parked. URs
# fold into their proven ready pose. Frankas rely on the sideways home
# instead (see HOME_XY); the tuck below is the FALLBACK if the sideways
# park is still too bulky: wire it by adding "franka": FRANKA_TUCK_JOINT_POS
# to TUCK_JOINT_POS. Sign note: the default stance pitches the shoulder
# toward the table with panda_joint2 = -0.569, so POSITIVE joint2 leans
# away; flip its sign if the video shows the fold going inward.
FRANKA_TUCK_JOINT_POS = {
    "panda_joint1": 0.0, "panda_joint2": 0.9, "panda_joint3": 0.0,
    "panda_joint4": -2.7, "panda_joint5": 0.0, "panda_joint6": 1.6,
    "panda_joint7": 0.785,
}
TUCK_JOINT_POS = {"ur10": UR_READY_JOINT_POS}

# ---------------------------------------------------------- exchange pads --
# "center" is reachable by all four arms; corner pads each sit in one
# UR/Franka overlap. Validate with zones.validate_pads once rasters exist.
EXCHANGE_PADS = {
    # Corner pads moved inward from (+-0.50, +-0.35) when the baskets gained
    # real walls: a wall large enough to contain a placement (half >= 0.17 m)
    # would have overhung a pad only 0.25 m away, and an object set down on
    # that pad would touch the wall. The pads have slack toward the centre;
    # the baskets do not (they are pinned by Franka reach). Zones, routes,
    # and reachability are unaffected: each pad stays in its own quadrant and
    # well inside both its arms' workspaces.
    "center": {"pos": (0.0, 0.0),     "arms": tuple(ARMS)},
    "pad_nw": {"pos": (-0.42, 0.28),  "arms": ("ur_w", "franka_n")},
    "pad_ne": {"pos": (0.42, 0.28),   "arms": ("ur_e", "franka_n")},
    "pad_se": {"pos": (0.42, -0.28),  "arms": ("ur_e", "franka_s")},
    "pad_sw": {"pos": (-0.42, -0.28), "arms": ("ur_w", "franka_s")},
}

# ---------------------------------------------------------------- objects --
OBJECT_SIZE = 0.05
OBJECT_SPAWN_Z = TABLE_H + OBJECT_SIZE / 2
MIN_OBJ_SPACING = 0.18                # teleported spawns keep this far from
                                      # active objects (overlap would eject)
NUM_POOL_OBJECTS = 16
PARK_POS = (4.0, 4.0, -1.0)
OBJECT_CATEGORIES = ["red", "green", "blue", "yellow"]
CATEGORY_RGB = {
    "red": (0.85, 0.10, 0.10), "green": (0.10, 0.70, 0.15),
    "blue": (0.10, 0.25, 0.85), "yellow": (0.90, 0.80, 0.10),
}

# ----------------------------------------------------------------- motion --
SIM_DT = 1.0 / 120.0
HOVER_Z = TABLE_H + 0.30              # legacy global (equals the UR value);
                                      # agent states use the PER-TYPE
                                      # ARM_TYPES['hover_z']: a Franka
                                      # hovering at UR height over a point
                                      # 0.6 m out runs out of arm (measured:
                                      # franka_n stalled over the centre pad
                                      # with residuals 0.125-0.18, four
                                      # aborts, task failed)
SETTLE_STEPS = 90
REACH_TOL = 0.02                      # arrival tolerance (m)
HANG = 0.10                           # carried object hangs this far below the EE
PLACE_CLEARANCE = 0.06                # extra release height so the wrist never
                                      # touches the set-down object (position-only
                                      # IK leaves wrist orientation free, and stall
                                      # acceptance can arrive up to LOOSE_TOL low)
ATTACH_TOL = 0.10                     # extra slack allowed when attaching

# ------------------------------------------------------------ reachability --
RASTER_RESOLUTION = 0.05              # m per cell (0.02 for the final run)
RASTER_DIR = "reachability/rasters"
RASTER_TEST_Z = TABLE_H + 0.15

# ---------------------------------------------------------------- layer 2 --
CENTER_RADIUS = 0.35                  # radius of the "center" lock zone (m)
LOCK_TIMEOUT_TICKS = 1800             # blocked this long -> requeue the task.
                                      # Recalibrated for the YCB scene: legs
                                      # take 600-1300 ticks (longer carries,
                                      # taller lifts) and five food items
                                      # funnel into one corner, so waits of
                                      # ~700 ticks are NORMAL queueing; the
                                      # old cube-era 720 read them as failure
DWELL_TICKS = 30                      # pause after attach/detach
STEP_TIMEOUT_TICKS = 900              # one motion step may take at most this

STALL_ACCEPT_TICKS = 120              # accept arrival after this long if close
LOOSE_TOL = 0.08                      # 'close' bound for stall acceptance (m)

# Idle/park positions: near each arm's own base, clear of the shared middle.
# Idle park positions. URs retreat well behind the shared space. Frankas
# park almost directly above their own bases: at (0, +-0.40) an idle Franka
# leaned forward with its forearm slanting over the table and a UR working a
# centre pick collided with it (position-only IK leaves the wrist free to
# stick out, and stall acceptance adds up to LOOSE_TOL of arrival error, so
# nominal gaps need real margin). At +-0.55 the parked arm stands as a
# compact near-vertical column at the table edge.
HOME_XY = {
    "ur_w": (-0.85, 0.0), "ur_e": (0.85, 0.0),
    # Franka homes are SIDEWAYS along each arm's own table edge. This
    # rotates the whole arm plane at the base joint, so the upper arm,
    # elbow, and forearm lie along the edge strip nothing else uses,
    # instead of leaning toward the centre. Opposite lateral sides so the
    # two parked arms occupy different quadrant corners.
    "franka_s": (-0.30, -0.68), "franka_n": (0.30, 0.68),
}

MAX_TASK_ATTEMPTS = 4                 # aborts before a task is marked failed
PAD_SKIP_RADIUS = 0.12                # handover planning ignores pads the
                                      # object already sits on (prevents a
                                      # degenerate pick-up-and-put-down leg)

# Per-object grasp specs: grasp_m is the smallest horizontal dimension the
# gripper must span; mass_kg the object mass. The YCB import fills this
# table; unknown objects fall back to _default (the small cube).
OBJECT_SPECS = {
    "_default": {"grasp_m": 0.05, "mass_kg": 0.05,
                 "rest_z": OBJECT_SPAWN_Z - TABLE_H},   # cube half-height
}
# --- arm-arm proximity watch (instrumentation, no control effect) ---------
PROX_CHECK_EVERY = 5        # ticks between pairwise EE distance checks
PROX_NEAR_MISS_M = 0.25     # closer than this -> one near_miss event
PROX_REARM_M = 0.30         # must separate past this before the pair can
                            # trigger again (hysteresis: one event per pass)

# --- no-progress stall abort -----------------------------------------------
STALL_ABORT_TICKS = 600     # with an ACTIVE goal, if the position error has
                            # not improved for this many consecutive ticks,
                            # the arm aborts and releases its zones. Bounds
                            # the damage of any IK stall: before this, a
                            # stalled franka_n camped on the CENTER lock for
                            # 2700 ticks x 4 attempts and starved four tasks.
                            # Lock waiting (no goal) is untouched: that is
                            # LOCK_TIMEOUT_TICKS territory.
STALL_MIN_IMPROVE = 0.01    # error must drop by this (m) to count as progress

# --- crowded-destination scatter ring ---------------------------------------
# Multiple objects share one basket. Setting every arrival down at the exact
# same coordinates materialises each new object inside the previous one and
# PhysX shoves the pile apart (observed: 5 food items -> early arrivals ended
# 42-51 cm from the basket they were correctly delivered to). Arrival n takes
# ring position n instead: first at the centre, later ones offset, all well
# inside CATCH radius, so no two objects are ever set down on one spot.
PLACE_CROWD_RADIUS = 0.12   # 'someone is already here' test radius
PLACE_RING = ((0.0, 0.0), (0.075, 0.0), (-0.075, 0.0), (0.0, 0.075),
              (0.0, -0.075), (0.055, 0.055), (-0.055, -0.055),
              (0.055, -0.055), (-0.055, 0.055))