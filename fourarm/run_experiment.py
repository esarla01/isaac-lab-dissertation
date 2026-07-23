"""Matrix runner: seeds x allocators x disruption profiles x repetitions.

Each cell of the matrix is one run_ycb_sort.py subprocess writing one
episode JSON with a deterministic name, so the runner is RESUMABLE: a
job whose JSON already exists is skipped. Videos are off by default
(pass --record to keep them). Wall-clock is dominated by VLM episodes
(~10 min each); the runner prints the job list and an estimate before
starting and after each episode.

Usage examples:
  python3 run_experiment.py --seeds 0 1 2 --allocators oracle opt \
      --profiles none mixed --reps 2
  python3 run_experiment.py --seeds 0 --allocators vlm --reps 3
"""

import argparse
import itertools
import os
import subprocess
import sys
import time

OUT_DIR = "out"
EST_MIN = {"oracle": 2.0, "b2": 2.0, "opt": 2.0, "vlm": 10.0}


def job_name(seed, alloc, profile, rep):
    return f"ep_s{seed}_{alloc}_{profile}_r{rep}.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--allocators", nargs="+", default=["oracle", "opt"],
                   choices=["oracle", "opt", "b2", "vlm"])
    p.add_argument("--profiles", nargs="+", default=["none"])
    p.add_argument("--reps", type=int, default=1,
                   help="repetitions per cell (use more for vlm)")
    p.add_argument("--layout", default="seeded",
                   help="layout mode passed through (seeded/designed)")
    p.add_argument("--record", action="store_true")
    p.add_argument("--max-ticks", type=int, default=12000)
    p.add_argument("--dry", action="store_true",
                   help="print the job list and estimate, run nothing")
    a = p.parse_args()

    if "vlm" in a.allocators and not os.environ.get("DASHSCOPE_API_KEY"):
        sys.exit("DASHSCOPE_API_KEY is not set but vlm is in the matrix")

    jobs = []
    for seed, alloc, prof, rep in itertools.product(
            a.seeds, a.allocators, a.profiles, range(a.reps)):
        name = job_name(seed, alloc, prof, rep)
        done = os.path.exists(os.path.join(OUT_DIR, name))
        jobs.append((seed, alloc, prof, rep, name, done))

    todo = [j for j in jobs if not j[5]]
    est = sum(EST_MIN[j[1]] for j in todo)
    print(f"[matrix] {len(jobs)} jobs total, {len(jobs)-len(todo)} already "
          f"done, {len(todo)} to run, estimated {est:.0f} min wall-clock")
    for j in jobs:
        print(f"  {'DONE' if j[5] else 'todo'}  {j[4]}")
    if a.dry or not todo:
        return

    t0 = time.time()
    for i, (seed, alloc, prof, rep, name, _) in enumerate(todo, 1):
        cmd = [sys.executable, "ycb/run_ycb_sort.py", "--headless",
               "--seed", str(seed), "--allocator", alloc,
               "--layout", a.layout, "--disruptions", prof,
               "--max-ticks", str(a.max_ticks), "--out-name", name]
        if a.record:
            cmd.append("--record")
        log = os.path.join(OUT_DIR, name.replace(".json", ".log"))
        print(f"[matrix] ({i}/{len(todo)}) {name} -> {log}", flush=True)
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(log, "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        ok = os.path.exists(os.path.join(OUT_DIR, name))
        el = (time.time() - t0) / 60
        print(f"[matrix]   rc={rc} json={'yes' if ok else 'MISSING'} "
              f"elapsed {el:.1f} min", flush=True)
        if rc != 0 and not ok:
            print(f"[matrix]   episode failed; continuing (see {log})")
    print(f"[matrix] finished in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
