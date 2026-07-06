"""Scene configuration: table, four arms, object pool, top-down camera.

Arm assets are the STOCK configs used by the official diff-IK tutorial:
FRANKA_PANDA_HIGH_PD_CFG and UR10_CFG from isaaclab_assets, unmodified apart
from base pose and the UR default joint state (its compact ready stance).
No grippers: grasping is kinematic (see arms.py).
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from isaaclab_assets import UR10_CFG
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

import cell_config as C


def _arm_cfg(name):
    spec = C.ARMS[name]
    if spec["type"] == "ur10":
        base = UR10_CFG
        init = base.init_state.replace(pos=spec["pos"], rot=spec["rot"],
                                       joint_pos=dict(C.UR_READY_JOINT_POS))
    else:
        base = FRANKA_PANDA_HIGH_PD_CFG
        init = base.init_state.replace(pos=spec["pos"], rot=spec["rot"])
    return base.replace(prim_path="{ENV_REGEX_NS}/" + name, init_state=init)


def _pool_object_cfg(i):
    category = C.OBJECT_CATEGORIES[i % len(C.OBJECT_CATEGORIES)]
    park = (C.PARK_POS[0] + 0.2 * i, C.PARK_POS[1], C.PARK_POS[2])
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/obj_" + f"{i:02d}",
        spawn=sim_utils.CuboidCfg(
            size=(C.OBJECT_SIZE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=0.9),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=C.CATEGORY_RGB[category]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=park),
    )


@configclass
class FourArmSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9)),
    )
    table_top = AssetBaseCfg(
        prim_path="/World/Table/Top",
        spawn=sim_utils.CuboidCfg(
            size=C.TABLE_TOP,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.46, 0.30)),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=0.9),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, C.TABLE_H - C.TABLE_TOP[2] / 2)),
    )

    ur_w = _arm_cfg("ur_w")
    ur_e = _arm_cfg("ur_e")
    franka_s = _arm_cfg("franka_s")
    franka_n = _arm_cfg("franka_n")

    # Top-down camera. Add "depth" to data_types when the deprojection
    # pipeline (zones.pixel_to_world) is needed.
    table_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/table_cam",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 5.0),
            rot=(0.7071, 0.0, 0.7071, 0.0),
            convention="world",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=32.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.1, 20.0),
        ),
        width=1024, height=1024,
    )


def add_object_pool(scene_cfg):
    """Attach the parked object pool. Returns the object attribute names."""
    names = []
    for i in range(C.NUM_POOL_OBJECTS):
        name = f"obj_{i:02d}"
        setattr(scene_cfg, name, _pool_object_cfg(i))
        names.append(name)
    return names
