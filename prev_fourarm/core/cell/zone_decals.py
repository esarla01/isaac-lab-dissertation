"""Zone decals: coloured patches on the table showing the five lock zones.

Purely visual (no collision, no physics), so runs behave identically with
decals on or off. Each quadrant is drawn as a thin tinted slab and the
centre as a tinted disc laid over them; the colours match the zone names
used in the lock ledger and the near-miss events, so a video and a log can
be read side by side.

Usage in a run script, after building the scene cfg:
    from core.cell.zone_decals import add_zone_decals
    add_zone_decals(cfg)                     # or add_zone_decals(cfg, on=args.zones)
"""

from core.cell import cell_config as C

DECAL_THICK = 0.002                    # slab thickness of a decal patch
# Decals sit 2 mm PROUD of the table top, in clear air.
# Why not flush or sunk: objects rest exactly AT the table surface (a
# cube's bottom is z=TABLE_H, zero clearance), so a flush decal is
# coplanar with the table and z-fights it (the table can win, and the
# decals vanish, which is what happened). Proud is unambiguous. The 2 mm
# intersection with the bottom of an object is invisible from the overhead
# camera (the object's own top face owns those pixels) and decals have no
# collision, so physics is untouched.
DECAL_Z = DECAL_THICK / 2 + 0.002      # patch centre above the table top
CENTER_LIFT = 0.001                    # centre disc sits above the quadrants
DECAL_ALPHA_HINT = 0.35                # kept in the colour choice, see below

# Zone colours. Deliberately desaturated so YCB objects (which are vivid)
# stay readable against them, and distinct in greyscale for print figures.
ZONE_RGB = {
    "nw":     (0.72, 0.80, 0.90),      # pale blue
    "ne":     (0.75, 0.88, 0.75),      # pale green
    "sw":     (0.92, 0.86, 0.70),      # pale sand
    "se":     (0.90, 0.78, 0.80),      # pale rose
    "center": (0.82, 0.78, 0.90),      # pale violet
}


def add_zone_decals(scene_cfg, on=True):
    """Attach five visual-only zone patches. Returns their prim names.

    Prints what it did: a silently-skipped feature is indistinguishable
    from a broken one, and 'I passed the flag but see nothing' should
    never be ambiguous.
    """
    if not on:
        print("[zones] decals OFF (pass --zones to tint the lock zones)",
              flush=True)
        return []
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    names = []
    qx, qy = C.TABLE_HALF_X / 2, C.TABLE_HALF_Y / 2
    quadrants = {
        "nw": (-qx, qy), "ne": (qx, qy), "sw": (-qx, -qy), "se": (qx, -qy),
    }
    for zone, (cx, cy) in quadrants.items():
        name = f"zone_{zone}"
        setattr(scene_cfg, name, AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(cx, cy, C.TABLE_H + DECAL_Z)),
            spawn=sim_utils.CuboidCfg(
                size=(C.TABLE_HALF_X, C.TABLE_HALF_Y, DECAL_THICK),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=ZONE_RGB[zone], roughness=0.9),
            ),
        ))
        names.append(name)

    # the centre disc sits slightly higher so it wins the overlap with the
    # four quadrant slabs it covers
    setattr(scene_cfg, "zone_center", AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/zone_center",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, C.TABLE_H + DECAL_Z + CENTER_LIFT)),
        spawn=sim_utils.CylinderCfg(
            radius=C.CENTER_RADIUS, height=DECAL_THICK,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=ZONE_RGB["center"], roughness=0.9),
        ),
    ))
    names.append("zone_center")
    print(f"[zones] decals ON: {len(names)} patches at z="
          f"{C.TABLE_H + DECAL_Z:.4f} (2 mm above the table top); "
          f"colours nw=blue ne=green sw=sand se=rose center=violet",
          flush=True)
    return names