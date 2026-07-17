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
        "mass_kg": 0.349, "rest_z": 0.032, "height": 0.068,
        "rot": None, "delicate": False,
    },
    "banana": {
        "usd": "011_banana.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.039, "grasp_authored": False,
        "mass_kg": 0.066, "rest_z": 0.015, "height": 0.074,
        "rot": None, "delicate": True,       # Franka-only (proposal Q3)
    },
    "gelatin_box": {
        "usd": "009_gelatin_box.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.073, "grasp_authored": False,
        "mass_kg": 0.097, "rest_z": 0.015, "height": 0.030,
        "rot": None, "delicate": False,
    },
    "meat_can": {
        "usd": "010_potted_meat_can.usd", "variant": "visual",
        "category": "food", "grasp_m": 0.084, "grasp_authored": False,
        "mass_kg": 0.370, "rest_z": 0.027, "height": 0.058,
        "rot": None, "delicate": False,      # 4 mm over Franka (Q1)
    },
    "mustard": {
        "usd": "006_mustard_bottle.usd", "variant": "physics",
        "category": "food", "grasp_m": 0.058, "grasp_authored": False,
        "mass_kg": 0.603, "rest_z": 0.096, "height": 0.191,
        "rot": _UP_X, "delicate": False,
    },
    # ---- kitchenware -------------------------------------------------------
    "mug": {
        "usd": "025_mug.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.081, "grasp_authored": False,
        "mass_kg": 0.118, "rest_z": 0.036, "height": 0.093,
        "rot": None, "delicate": False,      # 1 mm over Franka (Q1)
    },
    "bowl": {
        "usd": "024_bowl.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.030, "grasp_authored": True,
        "mass_kg": 0.147, "rest_z": 0.025, "height": 0.055,
        "rot": _UP_X, "delicate": False,     # rim grasp (Q2)
    },
    "pitcher": {
        "usd": "019_pitcher_base.usd", "variant": "visual",
        "category": "kitchenware", "grasp_m": 0.133, "grasp_authored": False,
        "mass_kg": 0.178, "rest_z": 0.118, "height": 0.242,
        "rot": _UP_X, "delicate": False,
    },
    # ---- tools --------------------------------------------------------------
    "power_drill": {
        "usd": "035_power_drill.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.050, "grasp_authored": True,
        "mass_kg": 0.895, "rest_z": 0.025, "height": 0.057,
        "rot": None, "delicate": False,      # handle grasp (Q2)
    },
    "large_clamp": {
        "usd": "051_large_clamp.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.122, "grasp_authored": False,
        "mass_kg": 0.125, "rest_z": 0.018, "height": 0.036,
        "rot": None, "delicate": False,
    },
    "wood_block": {
        "usd": "036_wood_block.usd", "variant": "visual",
        "category": "tools", "grasp_m": 0.090, "grasp_authored": False,
        "mass_kg": 0.729, "rest_z": 0.045, "height": 0.091,
        "rot": None, "delicate": False,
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
