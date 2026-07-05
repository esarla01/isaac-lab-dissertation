# Four-Arm Cell, Layer 1 (simplified)

Two UR10 and two Franka arms around a shared table in Isaac Lab, moving
concurrently, with kinematic grasping, a seeded disruption engine,
reachability rasters, and a top-down camera. Seven files, two classes.

## Documentation lineage

The entire controller is the official differential-IK tutorial, applied four
times. The two arm types are exactly the tutorial's two supported robots
(`--robot franka_panda` and `--robot ur10`), so every line can be checked
against real documentation:

- Tutorial: https://isaac-sim.github.io/IsaacLab/main/source/tutorials/05_controllers/run_diff_ik.html
- Script (also in your install): `IsaacLab/scripts/tutorials/05_controllers/run_diff_ik.py`
- Controller API and solver parameters: https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.controllers.html

The ONE addition over the tutorial (flagged in `arms.py`): the PhysX Jacobian
is world-frame and the tutorial's robot stands at the origin, so it uses the
Jacobian directly. Our bases are yawed, so the Jacobian is rotated into the
base frame first. The API docs explicitly leave frame consistency to the
user; that rotation is the whole difference.

## Files

| File | Purpose |
|---|---|
| `cell_config.py` | All geometry and constants |
| `arms.py` | `Arm` (tutorial IK step, kinematic attach/detach, disable) and `Cell` (the one shared loop: every arm steps, sim steps once, which is what makes motion concurrent) |
| `scene_cfg.py` | Table, four stock-config arms, object pool, top-down camera |
| `disruptions.py` | Seeded D1 to D4 event engine |
| `zones.py` | Reachability raster queries, pad validation, pixel deprojection |
| `reachability/gen_reachability.py` | Offline raster sweep |
| `run_smoke_test.py` | Acceptance test |

## Run order

```bash
python3 -m py_compile *.py reachability/*.py     # instant syntax gate
python3 run_smoke_test.py --headless              # acceptance test
python3 reachability/gen_reachability.py --headless --resolution 0.1   # quick rasters
python3 reachability/gen_reachability.py --headless                     # full rasters
```

Then validate pads and get the zone figure:

```python
from zones import ZoneMap
zm = ZoneMap()
print(zm.validate_pads())     # every pad must be True
zm.reachability_overlay()     # 0..4 arm-count map, a ready thesis figure
```

Inspect `out/smoke_rgb.png`; it is the exact view the MLLM receives later.

## Scoping decisions (state these in the thesis)

No grippers and no contact physics: objects kinematically attach and hang
below the end effector. Stock UR10 stands in for the UR10e (same tutorial
asset; kinematic differences are irrelevant to the allocation study). Arm
deconfliction is Layer 2's zone locks, so scripted tests keep arms in their
own regions. Objects pre-spawn in a parked pool and teleport in.

## Tuning knobs, all documented

Convergence too slow or jittery near singular poses: the dls solver's
`lambda_val` (default 0.01) and the other methods' `k_val` in
`DifferentialIKControllerCfg.ik_params`; see the controller API page.
