"""YCB object registry (step 2 of the YCB migration).

The single source of truth for the experiment's object cast. Everything
here traces to a source: sizes and rest heights were MEASURED in Isaac by
run_ycb_probe (upright pose); masses are the real product weights from the
YCB dataset (Calli et al. 2015), because the sim's auto-computed masses
assume solid volume; grasp widths are the measured minimum horizontal
dimension, EXCEPT the two authored exceptions flagged grasp_authored
(bounding boxes are conservative for non-convex shapes: the drill is
grasped by its handle, the bowl by its rim). The delicate flag marks
objects requiring force-controlled grasping (Franka-only), an authored
modelling attribute pending supervisor sign-off (proposal Q3).

Consumers: the scene builder (usd/variant/rot/rest_z), cell_config's
can_grasp via register_specs (grasp_m/mass_kg/delicate), the state builder
and oracle (category).
"""

YCB_PHYS = "Props/YCB/Axis_Aligned_Physics"
YCB_VIS = "Props/YCB/Axis_Aligned"
_UP_X = (0.7071, 0.7071, 0.0, 0.0)      # 90 deg about X: stands the
                                        # sideways-authored assets upright

YCB = {
    # ---- food -------------------------------------------------------------
    "soup_can": {
        "usd": "005_tomato_soup_can.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.068, "grasp_authored": False,
        "mass_kg": 0.349, "rest_z": 0.032, "height": 0.068, "footprint_m": 0.066,
        "rot": None, "delicate": False,
    },
    "banana": {
        "usd": "011_banana.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.039, "grasp_authored": False,
        "mass_kg": 0.236, "rest_z": 0.015, "height": 0.074, "footprint_m": 0.197,
        "rot": None, "delicate": True,       # Franka-only (proposal Q3)
    },
    "gelatin_box": {
        "usd": "009_gelatin_box.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.073, "grasp_authored": False,
        "mass_kg": 0.176, "rest_z": 0.015, "height": 0.030, "footprint_m": 0.089,
        "rot": None, "delicate": False,
    },
    "meat_can": {
        "usd": "010_potted_meat_can.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.084, "grasp_authored": False,
        "mass_kg": 0.407, "rest_z": 0.027, "height": 0.058, "footprint_m": 0.102,
        "rot": None, "delicate": False,      # 4 mm over Franka (Q1)
    },
    "mustard": {
        # LYING, not standing: rot is None, so it rests as authored. Spawned
        # upright it was knocked over almost every run.
        #
        # grasp_m CORRECTED 2026-08-02 from 0.058 to 0.096. The row had the
        # UPRIGHT grasp width against the LYING rest_z and height, mixing
        # two poses. Probed on 2026-08-02:
        #     lying    0.096 x 0.191 x 0.058   min_grasp 0.096
        #     upright  0.096 x 0.058 x 0.191   min_grasp 0.058
        # Lying, the narrow horizontal axis is 9.6 cm, which is OVER the
        # Franka's 8.0 cm limit, so this is a UR-ONLY object and was not
        # one before.
        #
        # Why it survived six episodes: grasping is KINEMATIC, the object
        # attaches at pick time rather than being closed on, so an
        # over-width grasp completes normally. can_grasp is the only thing
        # enforcing the limit and it was reading the wrong number. Every
        # episode containing the mustard gave it to franka_n and every one
        # succeeded. The fix is a PERMISSIVENESS fix: it removes options,
        # so nothing previously rejected becomes accepted.
        "usd": "006_mustard_bottle.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.096, "grasp_authored": False,
        "mass_kg": 0.603, "rest_z": 0.028, "height": 0.058, "footprint_m": 0.191,
        "rot": None, "delicate": False,      # no _UP_X: rests as authored
    },
    # ---- kitchenware -------------------------------------------------------
    "mug": {
        "usd": "025_mug.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.081, "grasp_authored": False,
        "mass_kg": 0.493, "rest_z": 0.036, "height": 0.093, "footprint_m": 0.117,
        "rot": None, "delicate": False,      # 1 mm over Franka (Q1)
    },
    "mug2": {
        # Second mug (the pitcher's replacement): same MEASURED asset and
        # facts as "mug", its own name and a blue tint so the two mugs
        # stay distinguishable in the overhead image (condition V would
        # otherwise face two identical objects).
        "usd": "025_mug.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.081, "grasp_authored": False,
        "mass_kg": 0.493, "rest_z": 0.036, "height": 0.093,
        "footprint_m": 0.117,
        "rot": None, "delicate": False,
        "tint": (0.15, 0.35, 0.85),
    },
    "bowl": {
        "usd": "024_bowl.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.030, "grasp_authored": True,
        "mass_kg": 0.670, "rest_z": 0.025, "height": 0.055, "footprint_m": 0.161,
        "rot": _UP_X, "delicate": True    # thin-walled: compliant force-
                                         # controlled grasp, Franka-only.
                                         # Reinstated 2026-07-19 WITH
                                         # EVIDENCE: pose probe OK/OK from
                                         # tuck, and the bowl was delivered
                                         # DIRECTLY by franka_n in the
                                         # 2026-07-19 run (ticks 1239-2586).
                                         # The first attempt failed because
                                         # of the missing Franka tuck,
                                         # since fixed,     # rim grasp (Q2)
    },
    # pitcher RETIRED from the cast 2026-07-19 (entry kept for reference):
    # knocked over (run 1), flung to the table edge (run 2), dropped
    # mid-carry (run 3), and its recovery chaos displaced the mug and bowl
    # past the scoring radius. A 24 cm object grasped mid-body extends
    # above the hand and fouls the wrist in transit: a shape problem, not
    # an allocation one. Replaced by the spoon below.
    # "pitcher": {
    #     "usd": "019_pitcher_base.usd", "variant": "visual",
    #     "category": "kitchenware", "grasp_m": 0.133, "grasp_authored": False,
    #     "mass_kg": 0.178, "rest_z": 0.118, "height": 0.242, "footprint_m": 0.142,
    #     "rot": _UP_X, "delicate": False,
    # },

    # spoon REMOVED 2026-07-19: the Isaac-packaged YCB library has NO
    # cutlery ("MISSING in both variants" from run_ycb_probe); the
    # fragile-kitchenware role moved to the bowl (measured, proven).
    # "spoon": {
    #     # PLACEHOLDER GEOMETRY: authored from official YCB dims, to be
    #     # replaced by run_ycb_probe measurements before Gate 3a is called
    #     # (the project rule: object facts are probe-measured, not assumed).
    #     "usd": "031_spoon.usd", "variant": "physics",
    #     "category": "kitchenware", "grasp_m": 0.020, "grasp_authored": True,
    #     "mass_kg": 0.030, "rest_z": 0.010, "height": 0.030,
    #     "footprint_m": 0.216,
    #     "rot": None,
    #     "delicate": True,   # thin stamped-metal handle: compliant,
    #                         # force-controlled grasp, so Franka-only. The
    #                         # fragile kitchenware role, restored now that
    #                         # the tuck fix makes the direct franka_n
    #                         # carry proven (probe OK/OK; bowl delivered
    #                         # directly in the 2026-07-19 run).
    # },

    # ---- tools --------------------------------------------------------------
    "power_drill": {
        "usd": "035_power_drill.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.050, "grasp_authored": True,
        "mass_kg": 1.216, "rest_z": 0.025, "height": 0.057, "footprint_m": 0.187,
        "rot": None, "delicate": False,      # handle grasp (Q2)
    },
    "large_clamp": {
        "usd": "051_large_clamp.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.122, "grasp_authored": False,
        "mass_kg": 0.358, "rest_z": 0.018, "height": 0.036, "footprint_m": 0.165,
        "rot": None, "delicate": False,
    },
    "wood_block": {
        "usd": "036_wood_block.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.090, "grasp_authored": False,
        "mass_kg": 1.580, "rest_z": 0.045, "height": 0.091, "footprint_m": 0.206,
        "rot": None, "delicate": False,
    },

    # ---- duplicates for the abundant-choice layout (2026-07-29) ------------
    # soup_can, gelatin_box and power_drill are the only objects TWO arms can
    # COMPLETE, meaning capable of the object AND able to reach its basket.
    # Every other object is single-arm wherever it is placed, because each
    # basket is reachable by exactly two arms and the capability table then
    # removes one of them. Duplicating these three is therefore the only way
    # to raise the mean number of feasible arms with the current asset set;
    # the alternative is adding a small non-delicate kitchenware asset, which
    # needs an in-sim measurement pass (run_ycb_probe).
    #
    # Same USD and the same MEASURED facts as the original, only the scene
    # key differs, exactly as mug2 already reuses 025_mug.usd. Appended at
    # the END on purpose: the runner casts list(YCB)[:--objects], so adding
    # entries here cannot change which objects any existing layout spawns.
    "soup_can2": {
        "usd": "005_tomato_soup_can.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.068, "grasp_authored": False,
        "mass_kg": 0.349, "rest_z": 0.032, "height": 0.068, "footprint_m": 0.066,
        "rot": None, "delicate": False,
        "tint": (0.90, 0.55, 0.10),   # distinguishable in condition V
    },
    "gelatin_box2": {
        "usd": "009_gelatin_box.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.073, "grasp_authored": False,
        "mass_kg": 0.176, "rest_z": 0.015, "height": 0.030, "footprint_m": 0.089,
        "rot": None, "delicate": False,
        "tint": (0.55, 0.15, 0.60),   # distinguishable in condition V
    },
    "power_drill2": {
        "usd": "035_power_drill.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.050, "grasp_authored": True,
        "mass_kg": 1.216, "rest_z": 0.025, "height": 0.057, "footprint_m": 0.187,
        "rot": None, "delicate": False,      # handle grasp (Q2)
        "tint": (0.10, 0.60, 0.55),   # distinguishable in condition V
    },
    "power_drill3": {
        "usd": "035_power_drill.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.050, "grasp_authored": True,
        "mass_kg": 1.216, "rest_z": 0.025, "height": 0.057, "footprint_m": 0.187,
        "rot": None, "delicate": False,      # handle grasp (Q2)
        "tint": (0.85, 0.75, 0.15),   # distinguishable in condition V
    },
    # ---- EX2 pose pairs (2026-08-02) ---------------------------------------
    # One object, two authored poses, differing in ONE thing: the capability
    # class. This is what EX2 measures, so the numbers are measured rather
    # than derived. All values from run_ycb_probe.py, 2026-08-02.
    #
    #   mustard_lying     0.096 m across  ->  URs only   (over the 0.080 limit)
    #   mustard_upright   0.058 m across  ->  all four arms
    #   meat_can_flat     0.084 m across  ->  URs only
    #   meat_can_onedge   0.058 m across  ->  all four arms
    #
    # Appended at the END on purpose: the runner casts list(YCB)[:--objects],
    # so adding entries here cannot change which objects any existing layout
    # spawns. Same precedent as mug2 and soup_can2. Each carries a tint so
    # the two poses are distinguishable in a frame.
    #
    # The mustard pair is the primary: it is the physics variant rather than
    # visual-only, its gap straddles the limit by 16 mm rather than 4 mm, and
    # lying versus standing is far more legible in an overhead frame than a
    # flat can lying flat versus balanced on edge.
    "mustard_lying": {
        "usd": "006_mustard_bottle.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.096, "grasp_authored": False,
        "mass_kg": 0.603, "rest_z": 0.028, "height": 0.058, "footprint_m": 0.191,
        "rot": None, "delicate": False,
        "tint": (0.95, 0.62, 0.02),   # TUPLE, not list: USD wants a
                                      # GfVec3f and a list arrives as
                                      # an array, which fails with a
                                      # type mismatch and silently
                                      # leaves the object untinted
    },
    "mustard_upright": {
        "usd": "006_mustard_bottle.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.058, "grasp_authored": False,
        "mass_kg": 0.603, "rest_z": 0.096, "height": 0.191, "footprint_m": 0.096,
        "rot": _UP_X, "delicate": False,
        "tint": (0.95, 0.62, 0.02),   # TUPLE, not list: USD wants a
                                      # GfVec3f and a list arrives as
                                      # an array, which fails with a
                                      # type mismatch and silently
                                      # leaves the object untinted
    },
    "meat_can_flat": {
        "usd": "010_potted_meat_can.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.084, "grasp_authored": False,
        "mass_kg": 0.407, "rest_z": 0.027, "height": 0.058, "footprint_m": 0.102,
        "rot": None, "delicate": False,
        "tint": (0.85, 0.30, 0.15),
    },
    "meat_can_onedge": {
        "usd": "010_potted_meat_can.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.058, "grasp_authored": False,
        "mass_kg": 0.407, "rest_z": 0.041, "height": 0.084, "footprint_m": 0.102,
        "rot": _UP_X, "delicate": False,
        "tint": (0.85, 0.30, 0.15),
    },
}

CATEGORIES = ("food", "kitchenware", "tools")


def usd_path(name, nucleus_dir):
    spec = YCB[name]
    folder = YCB_PHYS if spec["variant"] == "physics" else YCB_VIS
    return f"{nucleus_dir}/{folder}/{spec['usd']}"


def register_specs(object_specs, scene_name, ycb_name):
    """Write this object's capability and geometry facts into
    cell_config.OBJECT_SPECS under its scene name, so can_grasp, the state
    builder, and the executive's set-down see them."""
    s = YCB[ycb_name]
    object_specs[scene_name] = {"grasp_m": s["grasp_m"],
                                "mass_kg": s["mass_kg"],
                                "delicate": s["delicate"],
                                "rest_z": s["rest_z"],
                                "footprint_m": s["footprint_m"],
                                "height": s["height"],
                                "category": s["category"]}


def apply_physics_schemas(prim_path):
    """Apply RigidBodyAPI + convex-hull collision to a visual-only asset,
    i.e. what the _Physics variant ships pre-applied. Call after the scene
    is built and BEFORE sim.reset(). (Proven by run_ycb_probe.)"""
    from pxr import Usd, UsdGeom, UsdPhysics
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim)
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
            mesh_api = UsdPhysics.MeshCollisionAPI.Apply(p)
            mesh_api.CreateApproximationAttr("convexHull")