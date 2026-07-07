"""Layer 4 live smoke test: ONE task, ONE real model call, recorded.

Runs a single simple transport (west object to a nw destination) with the
VLM allocator in condition A against the real endpoint. Prints the model's
decision, its validity, the wall-clock latency, and the final verdict.

Requires in the environment:
  QWEN_ENDPOINT   e.g. https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions
  QWEN_MODEL      e.g. qwen-vl-max
  QWEN_API_KEY    your key (never stored in code)

Run:  python3 run_layer4_live.py --headless --record
      python3 run_layer4_live.py --headless --condition B --record
"""

import argparse
import os
import sys
import time

# fail fast, before Isaac spends a minute launching
_missing = [v for v in ("QWEN_ENDPOINT", "QWEN_API_KEY") if v not in os.environ]
if _missing:
    sys.exit(f"[L4 live] missing environment variables: {_missing}. "
             f"Export them in this shell first.")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--record", action="store_true", help="write MP4 of the run")
parser.add_argument("--condition", default="A", choices=["A", "B"],
                    help="prompt condition: A ground-truth JSON, B image")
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
from recorder import Recorder                          # noqa: E402
from vlm_allocator import VLMAllocator, openai_chat    # noqa: E402


def timed_model(messages, timeout=60.0):
    """openai_chat wrapped with wall-clock latency capture."""
    t0 = time.time()
    text = openai_chat(messages, timeout=timeout)
    timed_model.latencies.append(time.time() - t0)
    return text


timed_model.latencies = []


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT))
    cfg = FourArmSceneCfg(num_envs=1, env_spacing=8.0)
    pool = add_object_pool(cfg)
    scene = InteractiveScene(cfg)
    sim.reset()
    arms = {n: Arm(n, scene, sim.device) for n in C.ARMS}
    cell = Cell(sim, scene, arms)
    if args_cli.record:
        cell.recorder = Recorder("out/layer4_live.mp4", every=8)
    engine = DisruptionEngine(scene, arms, pool, seed=0, profile="none",
                              device=sim.device)
    zonemap = ZoneMap()
    cell.settle()

    holder = {}
    alloc = VLMAllocator(lambda: holder["c"], engine,
                         condition=args_cli.condition, model_fn=timed_model,
                         timeout=60.0)
    coord = Coordinator(cell, zonemap, allocate=alloc, engine=engine)
    holder["c"] = coord

    obj = engine.activate_object(-0.85, 0.15)          # ur_w territory
    cell.hold(60)
    coord.submit(obj, (-0.60, 0.0))                    # nw destination
    print(f"[L4 live] condition {args_cli.condition}: one task, "
          f"{obj} -> (-0.60, 0.00). Calling the model...", flush=True)

    done = False
    for t in range(6000):
        coord.tick()
        cell.tick(render=(t % 2 == 0))
        if not coord.pending():
            done = True
            break

    print("\n[L4 live] DECISION LOG")
    for entry in alloc.log:
        print("  " + json.dumps(entry))
    print(f"[L4 live] stats: {alloc.stats}")
    if timed_model.latencies:
        lat = ", ".join(f"{v:.2f}s" for v in timed_model.latencies)
        print(f"[L4 live] model latency per call: {lat}")
    print(f"[L4 live] task completed: {done}")
    used_model = alloc.stats["valid_first"] + alloc.stats["valid_after_feedback"]
    print(f"[L4 live] VERDICT: "
          f"{'PASS' if done and used_model >= 1 else 'CHECK LOG'} "
          f"(model decisions used: {used_model}, fallbacks: "
          f"{alloc.stats['fallback']}, errors: {alloc.stats['errors']})")
    if cell.recorder is not None:
        cell.recorder.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
