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

import os
import sys

# This script lives in ycb/, one level below the core modules. Put the
# parent folder on the import path so core imports resolve when launched
# as `python3 ycb/run_ycb_*.py` from the project root (or from anywhere).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--record", action="store_true")
parser.add_argument("--max-ticks", type=int, default=12000,
                    help="hard episode cap; the run finalises (RESULT, "
                         "episode JSON, video) when it fires. The old "
                         "implicit cap was 60000, ~40 min of watching a "
                         "wedged cell before outputs appeared")
parser.add_argument("--objects", type=int, default=11,
                    help="number of objects to spawn (1-11, registry order); "
                         "small counts make cheap live-model runs")
parser.add_argument("--layout", default="designed",
                    choices=["designed", "seeded"],
                    help="designed: the hand-placed demo layout (sampler "
                         "auto-places any cast object it doesn't name). "
                         "seeded: fully generated from --seed, the same "
                         "generator the experiment matrix uses")
parser.add_argument("--disruptions", default="none",
                    help="disruption profile passed to the engine "
                         "(e.g. none, mixed)")
parser.add_argument("--out-name", default=None,
                    help="episode JSON filename (for the matrix runner's "
                         "resumability); default keeps the timestamp name")
parser.add_argument("--seed", type=int, default=0,
                    help="layout seed (also recorded in the episode JSON)")
parser.add_argument("--allocator", default="oracle",
                    choices=["oracle", "vlm", "b2", "opt"],
                    help="oracle: destinations from the category table (rule "
                         "baseline). vlm: the model chooses each basket")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils                       # noqa: E402
from isaaclab.scene import InteractiveScene            # noqa: E402

from core.cell import cell_config as C                                # noqa: E402
from core.cell.scene_cfg import FourArmSceneCfg                  # noqa: E402
from ycb_scene import (add_baskets, add_ycb_pool, spawn_specs, verify_basket_capacity,
                       validate_layout,     # noqa: E402
                       oracle_dest, category_of, BASKETS,
                       CATEGORY_BASKET, CATCH_RADIUS)
from ycb_objects import apply_physics_schemas          # noqa: E402
from core.cell.arms import Arm, Cell                             # noqa: E402
from core.control.disruptions import DisruptionEngine               # noqa: E402
from core.cell.zones import ZoneMap                              # noqa: E402
from core.control.tasks import Coordinator                          # noqa: E402
from instrumentation.recorder import Recorder                          # noqa: E402
from core.decision.vlm_allocator import VLMAllocator                 # noqa: E402

# The hand-placed demo layout, keyed BY NAME so registry growth can never
# silently shift pairings. Any cast object missing from this dict is
# auto-placed by the seeded sampler, so adding an object to the experiment
# is a registry edit ONLY. ~8 direct tasks, 3 handovers by design; the
# delicate banana starts in franka_n's reach.
DESIGNED = {
    "soup_can":     (-0.82, 0.22),   # food nw: ur_w direct (off the wall face)
    "banana":       (0.05, 0.30),    # food nw: franka_n direct (delicate)
    "gelatin_box":  (0.82, 0.22),    # food nw: HANDOVER (ur_e side, off the wall)
    "meat_can":     (-0.85, -0.25),  # food nw: ur_w direct (UR-only)
                                     #   (moved off the grown tools wall:
                                     #    old spot left 3.5 cm to the wall
                                     #    face vs a 5 cm half-width)
    "mustard":      (0.75, -0.25),   # food nw: HANDOVER (ur_e side)
    "mug":          (0.30, 0.55),    # kitchenware ne: ur_e direct (UR-only)
    "bowl":         (-0.30, 0.55),   # kitchenware ne: franka_n direct
    "mug2":         (0.65, 0.02),    # kitchenware ne: ur_e direct (UR-only;
                                     #   the pitcher's old solved spot, same
                                     #   delivery pattern)
    "power_drill":  (-0.65, -0.02),  # tools sw: ur_w direct
    "large_clamp":  (0.40, -0.05),   # tools sw: HANDOVER (UR-only, east)
                                     #   (moved when the pads moved inward
                                     #    for the basket walls: the old spot
                                     #    sat 13 cm from pad_se, close enough
                                     #    that an object placed on that pad
                                     #    would touch it)
    "wood_block":   (-0.15, -0.25),  # moved 2026-07-19: the old spot
                                     #   (-0.15,-0.45) was 0.21 m from
                                     #   franka_s's base, inside its parked
                                     #   fold, which nudged the wood into
                                     #   the dead zone and FAILED the task  # tools sw: ur_w direct (UR-only)
}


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
    engine = DisruptionEngine(scene, arms, pool, seed=args_cli.seed,
                              profile=args_cli.disruptions,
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
    elif args_cli.allocator == "opt":
        from core.decision.optimal_allocator import OptimalAllocator
        holder = {}
        opt = OptimalAllocator(lambda: holder["c"],
                               dest_resolver=lambda t: oracle_dest(
                                   category_of(t.obj)))
        coord = Coordinator(cell, zonemap, allocate=opt, engine=engine)
        holder["c"] = coord
        alloc = opt                    # logger records stats + matrix log
    elif args_cli.allocator == "b2":
        from core.control.tasks import make_contention_aware_allocate
        alloc = None
        coord = Coordinator(cell, zonemap, engine=engine)
        coord.allocate = make_contention_aware_allocate(coord.locks)
    else:
        alloc = None
        coord = Coordinator(cell, zonemap, engine=engine)

    # spawn the cast and submit one task per object. In vlm mode the task
    # has NO destination: choosing the basket IS the allocator's job.
    from ycb_objects import YCB
    from ycb_scene import sample_layout
    cast = list(YCB)[:max(1, min(args_cli.objects, len(YCB)))]
    spawns = sample_layout(
        cast, seed=args_cli.seed,
        designed=(DESIGNED if args_cli.layout == "designed" else None))
    validate_layout(spawns, cast)          # belt and braces
    verify_basket_capacity([f"ycb_{n}" for n in cast])
    names = []
    for x, y in spawns:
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

    for t in range(args_cli.max_ticks):
        coord.tick()
        cell.tick(render=args_cli.record or (t % 4 == 0))
        if t % 1200 == 0:
            todo = sum(1 for k in coord.pool if not k.done and not k.failed)
            print(f"[ycb] tick {t:>6}  tasks left {todo}")
        if not coord.pending():
            break
    else:
        left = [k for k in coord.pool if not k.done and not k.failed]
        coord.event("tick_limit",
                    text=(f"\n[ycb] TICK LIMIT ({args_cli.max_ticks}) "
                          f"reached with {len(left)} task(s) unfinished: "
                          f"{[(k.id, k.obj) for k in left]}"),
                    limit=args_cli.max_ticks,
                    unfinished=[[k.id, k.obj] for k in left])

    print("\n[ycb] RESULT")
    correct = 0
    objects_report = []
    for name in names:
        cat = category_of(name)
        bx, by = oracle_dest(cat)
        p = scene[name].data.root_pos_w[0]
        d = math.hypot(float(p[0]) - bx, float(p[1]) - by)
        ok = d < CATCH_RADIUS
        correct += ok
        objects_report.append({"name": name, "category": cat,
                               "dist_cm": round(d * 100, 1),
                               "sorted": bool(ok)})
        print(f"  {name:>16} ({cat:>11}): {d*100:5.1f} cm from its basket  "
              f"{'SORTED' if ok else 'MISPLACED'}")
    verdict = "PASS" if correct == len(names) else "CHECK"
    print(f"\n[ycb] {correct}/{len(names)} objects in the right basket, "
          f"requeues={coord.m.requeued}, "
          f"blocked_ticks={sum(coord.m.blocked.values())}")
    print(f"[ycb] VERDICT: {verdict}")
    from instrumentation.episode_logger import EpisodeLogger
    from core.decision.state_builder import PROMPT_VERSION
    EpisodeLogger(seed=args_cli.seed, layout=args_cli.layout,
                  allocator=args_cli.allocator,
                  condition=(alloc.condition if alloc is not None else None),
                  prompt_version=PROMPT_VERSION, scene="ycb",
                  objects=len(names)).finish(
        coord, alloc=alloc, objects=objects_report, verdict=verdict,
        filename=args_cli.out_name,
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