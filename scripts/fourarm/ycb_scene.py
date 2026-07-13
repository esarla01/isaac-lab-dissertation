"""YCB sorting scene (step 3 of the YCB migration).

Three CATEGORY baskets (food / kitchenware / tools) replace the four
colour baskets, and the object pool is built from the ycb_objects
registry instead of coloured cubes.

Basket positions satisfy three constraints at once:
  1. each in its own corner lock zone (sorting streams never contend)
  2. each reachable by exactly one UR and one Franka (capability matters
     at delivery; verify against the measured rasters with
     zones.ZoneMap once on the server, like validate_pads)
  3. each MORE than CATCH_RADIUS from every exchange pad (the old colour
     layout had basket-pad separation of 0.158 m against a 0.16 m catch
     radius, a latent false-positive in scoring)
Deliberate asymmetry: with three baskets in four corners, franka_n serves
two baskets and franka_s one.

The delicate banana's basket (food, nw) is franka_n-reachable, and a
banana in franka_s territory has a legal all-Franka relay via the centre
pad, so delicate handovers exist in this scene.
"""

import cell_config as C
from ycb_objects import YCB, CATEGORIES, usd_path, register_specs

BASKETS = {
    "basket_food":        {"pos": (-0.70, 0.50), "zone": "nw",
                           "rgb": (0.15, 0.65, 0.20),
                           "arms": ("ur_w", "franka_n")},
    "basket_kitchenware": {"pos": (0.70, 0.50), "zone": "ne",
                           "rgb": (0.15, 0.30, 0.80),
                           "arms": ("ur_e", "franka_n")},
    "basket_tools":       {"pos": (-0.70, -0.50), "zone": "sw",
                           "rgb": (0.45, 0.45, 0.50),
                           "arms": ("ur_w", "franka_s")},
}

CATEGORY_BASKET = {cat: f"basket_{cat}" for cat in CATEGORIES}
BASKET_SIZE = (0.30, 0.30, 0.008)      # thin visual pad, no collision
CATCH_RADIUS = 0.16                    # scored as sorted if within this


def oracle_dest(category):
    """Ground-truth destination for a category (scoring truth, and the
    rule baseline's knowledge in oracle mode)."""
    return BASKETS[CATEGORY_BASKET[category]]["pos"]


def category_of(scene_name):
    """Category of a pooled object from its scene name (ycb_<registry>)."""
    return YCB[scene_name.removeprefix("ycb_")]["category"]


def add_baskets(scene_cfg):
    """Attach the three basket pads. Visual only: no collision, so the
    kinematic set-down physics is unchanged."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    for name, spec in BASKETS.items():
        x, y = spec["pos"]
        setattr(scene_cfg, name, AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(x, y, C.TABLE_H + BASKET_SIZE[2] / 2)),
            spawn=sim_utils.CuboidCfg(
                size=BASKET_SIZE,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=spec["rgb"]),
            ),
        ))
    return list(BASKETS)


def add_ycb_pool(scene_cfg, cast=None):
    """Attach the YCB object pool (parked off-table) from the registry.
    Returns (scene_names, needs_schema): apply_physics_schemas must be
    called for every name in needs_schema after the scene is built and
    BEFORE sim.reset(). Also registers every object's capability and
    geometry facts into cell_config.OBJECT_SPECS."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
    names, needs_schema = [], []
    for i, ycb_name in enumerate(cast or list(YCB)):
        spec = YCB[ycb_name]
        scene_name = f"ycb_{ycb_name}"
        park = (C.PARK_POS[0] + 0.35 * i, C.PARK_POS[1], C.PARK_POS[2])
        setattr(scene_cfg, scene_name, RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + scene_name,
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_path(ycb_name, ISAAC_NUCLEUS_DIR),
                rigid_props=(sim_utils.RigidBodyPropertiesCfg()
                             if spec["variant"] == "physics" else None),
                collision_props=(sim_utils.CollisionPropertiesCfg()
                                 if spec["variant"] == "physics" else None),
                mass_props=None,        # masses authored in the registry
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=park,
                rot=spec["rot"] or (1.0, 0.0, 0.0, 0.0)),
        ))
        register_specs(C.OBJECT_SPECS, scene_name, ycb_name)
        names.append(scene_name)
        if spec["variant"] != "physics":
            needs_schema.append(scene_name)
    return names, needs_schema


def spawn_specs():
    """Per-object spawn poses for the DisruptionEngine: true rest height
    (slightly above, to settle) and the upright rotation."""
    out = {}
    for ycb_name, spec in YCB.items():
        out[f"ycb_{ycb_name}"] = {
            "z": C.TABLE_H + spec["rest_z"] + 0.005,
            "rot": spec["rot"],
        }
    return out
