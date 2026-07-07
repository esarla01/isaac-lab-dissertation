"""Layer 4 acceptance test, mock model, no GPU or network.

Verifies the VLM allocator's decision flow end to end against a scripted
model:
  1. a VALID decision executes and the task completes
  2. an INVALID first decision (unreachable arm) triggers ONE feedback
     re-prompt; a valid second decision executes
  3. a model ERROR falls back to the rule and still completes the task
  4. a NO-OP (-1) decision assigns nothing that round

Run:  python3 run_layer4_test.py --headless
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json                                            # noqa: E402
import isaaclab.sim as sim_utils                       # noqa: E402
from isaaclab.scene import InteractiveScene            # noqa: E402

import cell_config as C                                # noqa: E402
from scene_cfg import FourArmSceneCfg, add_object_pool  # noqa: E402
from arms import Arm, Cell                             # noqa: E402
from disruptions import DisruptionEngine               # noqa: E402
from zones import ZoneMap                              # noqa: E402
from tasks import Coordinator                          # noqa: E402
from vlm_allocator import VLMAllocator                 # noqa: E402


class ScriptedModel:
    """Returns queued replies; records how many times it was called."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, messages, timeout=30.0):
        self.calls += 1
        if not self.replies:
            return json.dumps({"task_id": -1, "arm": None})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return json.dumps(r) if isinstance(r, dict) else r


def build_world():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT))
    cfg = FourArmSceneCfg(num_envs=1, env_spacing=8.0)
    pool = add_object_pool(cfg)
    scene = InteractiveScene(cfg)
    sim.reset()
    arms = {n: Arm(n, scene, sim.device) for n in C.ARMS}
    cell = Cell(sim, scene, arms)
    engine = DisruptionEngine(scene, arms, pool, seed=0, profile="none",
                              device=sim.device)
    zonemap = ZoneMap()
    cell.settle()
    return sim, cell, engine, zonemap


def run_round(cell, coord, max_ticks=4000):
    for _ in range(max_ticks):
        coord.tick()
        cell.tick(render=False)
        if not coord.pending():
            return True
    return False


def make_coord(cell, engine, zonemap, model, condition="A"):
    holder = {}
    alloc = VLMAllocator(lambda: holder["c"], engine, condition=condition,
                         model_fn=model)
    coord = Coordinator(cell, zonemap, allocate=alloc, engine=engine)
    holder["c"] = coord
    return coord, alloc


def main():
    sim, cell, engine, zonemap = build_world()
    results = {}

    # object reachable by ur_w directly to a nw destination
    o = engine.activate_object(-0.85, 0.15)
    cell.hold(60)

    # ---- 1. valid decision executes -----------------------------------------
    model = ScriptedModel([{"task_id": 0, "arm": "ur_w", "via_pad": None,
                            "reason": "ur_w reaches both"}])
    coord, alloc = make_coord(cell, engine, zonemap, model)
    coord.submit(o, (-0.60, 0.0))
    done = run_round(cell, coord)
    results["valid_executes"] = done and alloc.stats["valid_first"] == 1
    print(f"[L4] 1 valid: done={done} stats={alloc.stats}")

    # ---- 2. invalid first, feedback, valid second ---------------------------
    engine.retire_all()
    o2 = engine.activate_object(-0.85, -0.15)
    cell.hold(60)
    # first names franka_n (cannot reach a west object); second fixes to ur_w
    model = ScriptedModel([
        {"task_id": 1, "arm": "franka_n", "via_pad": None, "reason": "wrong"},
        {"task_id": 1, "arm": "ur_w", "via_pad": None, "reason": "corrected"}])
    coord, alloc = make_coord(cell, engine, zonemap, model)
    coord.submit(o2, (-0.60, 0.0))
    done = run_round(cell, coord)
    results["feedback_retry"] = (done and alloc.stats["valid_after_feedback"] == 1
                                 and model.calls >= 2)
    print(f"[L4] 2 feedback: done={done} calls={model.calls} stats={alloc.stats}")

    # ---- 3. model error -> rule fallback ------------------------------------
    engine.retire_all()
    o3 = engine.activate_object(-0.85, 0.10)
    cell.hold(60)
    model = ScriptedModel([RuntimeError("network down")])
    coord, alloc = make_coord(cell, engine, zonemap, model)
    coord.submit(o3, (-0.60, 0.0))
    done = run_round(cell, coord)
    results["error_fallback"] = (done and alloc.stats["errors"] == 1
                                 and alloc.stats["fallback"] == 0)
    # note: on error we set cached None -> rule handles it directly this round
    print(f"[L4] 3 error->rule: done={done} stats={alloc.stats}")

    # ---- 4. no-op decision assigns nothing ----------------------------------
    engine.retire_all()
    o4 = engine.activate_object(-0.85, 0.0)
    cell.hold(60)
    model = ScriptedModel([{"task_id": -1, "arm": None}])
    coord, alloc = make_coord(cell, engine, zonemap, model)
    coord.submit(o4, (-0.60, 0.0))
    # run a few ticks; the task must remain unassigned while model says -1
    for _ in range(300):
        coord.tick(); cell.tick(render=False)
    unassigned = all(ag.task is None for ag in coord.agents.values())
    results["noop_holds"] = unassigned and alloc.stats["noop"] >= 1
    print(f"[L4] 4 noop: unassigned={unassigned} stats={alloc.stats}")

    print("\n[L4] SUMMARY")
    for k, v in results.items():
        print(f"  {k:>16}: {'PASS' if v else 'FAIL'}")
    simulation_app.close()


if __name__ == "__main__":
    main()
