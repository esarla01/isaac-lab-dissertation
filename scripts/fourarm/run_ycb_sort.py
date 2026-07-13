"""YCB sorting demo (step 3b): kitchen objects into CATEGORY baskets.

The YCB sibling of run_sorting_demo.py, same proven loop, three changes:
the pool comes from the ycb_objects registry (with physics schemas applied
to visual-only assets between scene build and sim.reset), spawning goes
through the pose-aware engine (upright rotations, true rest heights), and
semantics are categories (food / kitchenware / tools) instead of colours.

Spawn layout is deliberate: 8 objects are direct-deliverable by some arm,
3 (gelatin_box, mustard, large_clamp) require a handover, and the delicate
banana starts in franka_n's reach with a Franka-reachable basket.

Run:  python3 run_ycb_sort.py --headless --record            (oracle)
      python3 run_ycb_sort.py --headless --allocator vlm     (model)
"""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--record", action="store_true")
parser.add_argument("--objects", type=int, default=11,
                    help="number of objects to spawn (1-11, registry order); "
                         "small counts make cheap live-model runs")
parser.add_argument("--allocator", default="oracle", choices=["oracle", "vlm"],
                    help="oracle: destinations from the category table (rule "
                         "baseline). vlm: the model chooses each basket")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils                       # noqa: E402
from isaaclab.scene import InteractiveScene            # noqa: E402

import cell_config as C                                # noqa: E402
from scene_cfg import FourArmSceneCfg                  # noqa: E402
from ycb_scene import (add_baskets, add_ycb_pool, spawn_specs,     # noqa: E402
                       oracle_dest, category_of, BASKETS,
                       CATEGORY_BASKET, CATCH_RADIUS)
from ycb_objects import apply_physics_schemas          # noqa: E402
from arms import Arm, Cell                             # noqa: E402
from disruptions import DisruptionEngine               # noqa: E402
from zones import ZoneMap                              # noqa: E402
from tasks import Coordinator                          # noqa: E402
from recorder import Recorder                          # noqa: E402
from vlm_allocator import VLMAllocator                 # noqa: E402

# One spawn spot per registry object, IN REGISTRY ORDER (activate_object
# pops the parked pool in creation order). Chosen so that ~8 tasks are
# direct-deliverable and 3 need handovers; all spots clear of pads,
# baskets, and each other.
SPAWNS = [
    (-0.80, 0.25),    # soup_can     -> food nw: ur_w direct
    (0.05, 0.30),     # banana       -> food nw: franka_n direct (delicate)
    (0.80, 0.25),     # gelatin_box  -> food nw: HANDOVER (ur_e side)
    (-0.75, -0.25),   # meat_can     -> food nw: ur_w direct (UR-only)
    (0.75, -0.25),    # mustard      -> food nw: HANDOVER (ur_e side)
    (0.30, 0.55),     # mug          -> kitchenware ne: ur_e direct (UR-only)
    (-0.30, 0.55),    # bowl         -> kitchenware ne: franka_n direct
    (0.90, -0.05),    # pitcher      -> kitchenware ne: ur_e direct (UR-only)
    (-0.90, -0.05),   # power_drill  -> tools sw: ur_w direct
    (0.15, -0.45),    # large_clamp  -> tools sw: HANDOVER (UR-only, east)
    (-0.15, -0.45),   # wood_block   -> tools sw: ur_w direct (UR-only)
]


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT))
    cfg = FourArmSceneCfg(num_envs=1, env_spacing=8.0)
    pool, needs_schema = add_ycb_pool(cfg)
    add_baskets(cfg)
    scene = InteractiveScene(cfg)
    # visual-only YCB assets: apply RigidBodyAPI + collision BEFORE reset,
    # the window where Isaac Lab checks for them (proven by run_ycb_probe)
    for name in needs_schema:
        apply_physics_schemas(f"/World/envs/env_0/{name}")
    sim.reset()
    arms = {n: Arm(n, scene, sim.device) for n in C.ARMS}
    cell = Cell(sim, scene, arms)
    if args_cli.record:
        cell.recorder = Recorder("out/ycb_sort.mp4", every=2, fps=30)
    engine = DisruptionEngine(scene, arms, pool, seed=0, profile="none",
                              device=sim.device, spawn_specs=spawn_specs())
    zonemap = ZoneMap()
    cell.settle()

    if args_cli.allocator == "vlm":
        holder = {}
        alloc = VLMAllocator(lambda: holder["c"], engine, condition="A",
                             baskets=BASKETS, timeout=60.0,
                             fallback_resolver=lambda t: oracle_dest(
                                 category_of(t.obj)))
        coord = Coordinator(cell, zonemap, allocate=alloc, engine=engine)
        holder["c"] = coord
    else:
        alloc = None
        coord = Coordinator(cell, zonemap, engine=engine)

    # spawn the cast and submit one task per object. In vlm mode the task
    # has NO destination: choosing the basket IS the allocator's job.
    names = []
    n_objects = max(1, min(args_cli.objects, len(SPAWNS)))
    for x, y in SPAWNS[:n_objects]:
        names.append(engine.activate_object(x, y))
    cell.hold(60)
    for name in names:
        cat = category_of(name)
        if args_cli.allocator == "vlm":
            coord.submit(name, None)
            print(f"[ycb] {name:>16} is {cat:>11} -> model must choose")
        else:
            coord.submit(name, oracle_dest(cat))
            print(f"[ycb] {name:>16} is {cat:>11} -> {CATEGORY_BASKET[cat]}")

    for t in range(60000):
        coord.tick()
        cell.tick(render=args_cli.record or (t % 4 == 0))
        if t % 1200 == 0:
            todo = sum(1 for k in coord.pool if not k.done and not k.failed)
            print(f"[ycb] tick {t:>6}  tasks left {todo}")
        if not coord.pending():
            break

    print("\n[ycb] RESULT")
    correct = 0
    for name in names:
        cat = category_of(name)
        bx, by = oracle_dest(cat)
        p = scene[name].data.root_pos_w[0]
        d = math.hypot(float(p[0]) - bx, float(p[1]) - by)
        ok = d < CATCH_RADIUS
        correct += ok
        print(f"  {name:>16} ({cat:>11}): {d*100:5.1f} cm from its basket  "
              f"{'SORTED' if ok else 'MISPLACED'}")
    print(f"\n[ycb] {correct}/{len(names)} objects in the right basket, "
          f"requeues={coord.m.requeued}, "
          f"blocked_ticks={sum(coord.m.blocked.values())}")
    print(f"[ycb] VERDICT: {'PASS' if correct == len(names) else 'CHECK'}")
    from episode_logger import EpisodeLogger
    from state_builder import PROMPT_VERSION
    EpisodeLogger(seed=0, allocator=args_cli.allocator,
                  condition=(alloc.condition if alloc is not None else None),
                  prompt_version=PROMPT_VERSION, scene="ycb",
                  objects=len(names)).finish(
        coord, alloc=alloc,
        extra_metrics={"sorted_correct": int(correct),
                       "sorted_total": len(names)})
    if alloc is not None:
        print(f"[ycb] model stats: {alloc.stats}")
        for entry in alloc.log:
            print("  " + str(entry))
    if cell.recorder is not None:
        cell.recorder.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
