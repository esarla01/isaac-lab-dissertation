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
    "franka": {"joint_names": ["panda_joint.*"], "ee_body": "panda_hand", "reach": 0.855},
    "ur10":   {"joint_names": [".*"],            "ee_body": "ee_link",    "reach": 1.30},
}

# Compact elbow-up rest stance for the URs (set as their default joint state
# in the scene config; low gravity torque, tool above the base).
UR_READY_JOINT_POS = {
    "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.57, "elbow_joint": 1.57,
    "wrist_1_joint": -1.57, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0,
}

# ---------------------------------------------------------- exchange pads --
# "center" is reachable by all four arms; corner pads each sit in one
# UR/Franka overlap. Validate with zones.validate_pads once rasters exist.
EXCHANGE_PADS = {
    "center": {"pos": (0.0, 0.0),     "arms": tuple(ARMS)},
    "pad_nw": {"pos": (-0.50, 0.35),  "arms": ("ur_w", "franka_n")},
    "pad_ne": {"pos": (0.50, 0.35),   "arms": ("ur_e", "franka_n")},
    "pad_se": {"pos": (0.50, -0.35),  "arms": ("ur_e", "franka_s")},
    "pad_sw": {"pos": (-0.50, -0.35), "arms": ("ur_w", "franka_s")},
}

# ---------------------------------------------------------------- objects --
OBJECT_SIZE = 0.05
OBJECT_SPAWN_Z = TABLE_H + OBJECT_SIZE / 2
NUM_POOL_OBJECTS = 16
PARK_POS = (4.0, 4.0, -1.0)
OBJECT_CATEGORIES = ["red", "green", "blue", "yellow"]
CATEGORY_RGB = {
    "red": (0.85, 0.10, 0.10), "green": (0.10, 0.70, 0.15),
    "blue": (0.10, 0.25, 0.85), "yellow": (0.90, 0.80, 0.10),
}

# ----------------------------------------------------------------- motion --
SIM_DT = 1.0 / 120.0
HOVER_Z = TABLE_H + 0.30
SETTLE_STEPS = 90
REACH_TOL = 0.02                      # arrival tolerance (m)
HANG = 0.10                           # carried object hangs this far below the EE
ATTACH_TOL = 0.10                     # extra slack allowed when attaching

# ------------------------------------------------------------ reachability --
RASTER_RESOLUTION = 0.05              # m per cell (0.02 for the final run)
RASTER_DIR = "reachability/rasters"
RASTER_TEST_Z = TABLE_H + 0.15

# ---------------------------------------------------------------- layer 2 --
CENTER_RADIUS = 0.35                  # radius of the "center" lock zone (m)
LOCK_TIMEOUT_TICKS = 720              # blocked this long -> requeue the task
DWELL_TICKS = 30                      # pause after attach/detach
STEP_TIMEOUT_TICKS = 900              # one motion step may take at most this

STALL_ACCEPT_TICKS = 120              # accept arrival after this long if close
LOOSE_TOL = 0.08                      # 'close' bound for stall acceptance (m)

# Idle/park positions: near each arm's own base, clear of the shared middle.
HOME_XY = {
    "ur_w": (-0.85, 0.0), "ur_e": (0.85, 0.0),
    "franka_s": (0.0, -0.40), "franka_n": (0.0, 0.40),
}
MAX_TASK_ATTEMPTS = 4                 # aborts before a task is marked failed
