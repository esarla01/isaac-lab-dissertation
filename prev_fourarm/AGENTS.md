# Project guide for AI coding assistants

MSc dissertation codebase (Imperial College London): "Multimodal LLM-Based
Dynamic Task Allocation and Workspace Deconfliction for a Heterogeneous
Four-Arm Collaborative Cell." Read this file fully before proposing
changes. Sections: what the project is, how to run it, the code map, key
interfaces, inviolable rules, known issues and roadmap, glossary, and the
checklist every change must pass.

## 1. What this project is

A simulated robot cell (NVIDIA Isaac Lab) with four arms around one table:
two UR10s on east/west (reach 1.30 m, grasp span 0.14 m, payload 10 kg)
and two Frankas on north/south (0.855 m, 0.08 m, 3 kg, force control).
The thesis compares FIVE task allocators under ONE identical sequential
single-decision protocol on identical seeded worlds:

| allocator | status | role |
|---|---|---|
| rule-based | built | greedy baseline; also the VLM's safety floor |
| market-based | NOT BUILT (next) | sequential-auction classical baseline |
| VLM, condition A | built | model sees ground-truth JSON state |
| VLM, condition B | built | same model; positions only from overhead image |
| optimal matcher | built, never run in Isaac | joint matching; measured ceiling |

Two co-equal axes: capability heterogeneity (reach, grasp span, payload,
delicacy) and runtime disruption (D1-D4). Architecture = guarded autonomy:
the model can make the cell slower, never unsafe, never stalled.

**The guard principle (apply it to every proposal):** the validator
enforces what MUST be true (safety, feasibility, liveness); the prompt
encourages what SHOULD be true; the metrics record what ACTUALLY
happened. Never put an efficiency check in a validator: valid-but-wasteful
decisions are flagged in the log (e.g. `unnecessary_pad`), not vetoed.

## 2. How to run things

The simulation ONLY runs on the remote GPU server (Isaac Lab installed);
locally you can compile, import non-Isaac modules, and run logic
harnesses. `run_*` scripts boot Isaac on import: never import them in
tests. All commands from the project root:

```bash
python3 -m py_compile *.py ycb/*.py reachability/*.py   # the compile gate
python3 run_sorting_demo.py --headless                  # cube regression (must stay 8/8)
python3 ycb/run_ycb_probe.py --headless                 # measure/verify YCB assets
python3 ycb/run_ycb_smoke.py --headless [--record]      # one can, one arm, one pick
python3 ycb/run_ycb_sort.py --headless [--record]       # full YCB episode, oracle
python3 ycb/run_ycb_sort.py --headless --allocator vlm  # model decides (needs endpoint)
python3 ycb/run_ycb_sort.py --headless --layout seeded --seed N   # generated world
```

VLM mode needs the DashScope international compatible-mode endpoint
(`qwen-vl-max`); the environment variables it reads are defined at the top
of `vlm_allocator.py`, and they die with the shell: re-export per session.
Every run writes `out/episode_*.json` (the audit trail) and, with
--record, an MP4.

## 3. Code map (file, job, and how freely you may touch it)

One flat directory plus two subfolders. Dependencies point strictly
downward; low layers never import high ones.

| file | job | touch policy |
|---|---|---|
| `cell_config.py` | every constant; `OBJECT_SPECS`; `can_grasp` | careful: everything reads it |
| `locks.py` / `zones.py` | zone mutexes / measured reachability rasters | frozen unless bug |
| `arms.py` | IK control, kinematic grasp and set-down | careful: physics scars, see rules |
| `scene_cfg.py` | Isaac scene: table, arms, camera, cube pool | frozen unless bug |
| `tasks.py` | Coordinator, per-arm state machines, rule allocator | careful: the heart |
| `disruptions.py` | D1-D4 engine, pose-aware spawn/teleport | careful |
| `state_builder.py` | state JSON + prompts (A/B); `PROMPT_VERSION` | version-bump on ANY wording/field change |
| `vlm_allocator.py` | guarded VLM loop: gate, validator, retry, floor | careful: most scars live here |
| `optimal_allocator.py` | matching ceiling | safe |
| `episode_logger.py` | one audit JSON per run | safe to extend, never remove fields |
| `recorder.py` | video | frozen |
| `run_smoke_test / run_layer2 / run_layer3 / run_sorting_demo` | the cube regression suite | do not modify; they must pass unchanged |
| `reachability/gen_reachability.py` | raster generator (data on server) | frozen |
| `ycb/ycb_objects.py` | REGISTRY: single source of truth for the 11 objects | the ONE file to edit to add/change an object |
| `ycb/ycb_scene.py` | category baskets, pool builder, layout sampler + validators | safe |
| `ycb/run_ycb_probe.py` | measures candidate assets in-sim | safe |
| `ycb/run_ycb_smoke.py` / `run_ycb_sort.py` | executive test / full episode | assembly only: no logic here |

Boundary: core knows about objects in general; only `ycb/` knows these
eleven. The registry publishes each object's facts into
`cell_config.OBJECT_SPECS` at pool-build time; `can_grasp`, the state
builder, and the executive's set-down all read from there. Spawn POSITIONS
are facts about an episode, not an object: they live in the layout sampler
or the designed dict, never in the registry. `ycb/` files begin with a
path header that adds the parent directory to `sys.path`.

## 4. Key interfaces (copy these, do not guess)

**The allocator slot** (all five allocators are drop-ins for it):
```python
allocate(task, obj_xy, idle_arms, zonemap) -> (arm_name|None, (x, y)|None, subtask|None)
```
Return a handover by returning the FIRST leg's arm, the pad position as
target, and a new `Task` for that leg as `subtask`; the coordinator parks
the parent with `waiting_on`.

**Task fields** (`tasks.Task`): `id, obj, dest, waiting_on, claimed, done,
failed, attempts, dest_by, submit_tick, claim_tick, done_tick`.
`dest_by` provenance values: `given | model | oracle | rule`.

**The model must answer ONLY this JSON** (see `state_builder.SYSTEM_PROMPT`):
```json
{"task_id": <int or -1>, "arm": "<name or null>", "via_pad": "<pad or null>",
 "basket": "<basket or null>", "reason": "<one sentence>"}
```
`task_id: -1` means a deliberate noop (waiting is legal and encouraged
when the right arm is busy).

**VLM stats keys** (must always reconcile with the decision log):
`calls, valid_first, valid_after_feedback, fallback, noop, errors,
rule_assigned, oracle_resolved, unnecessary_pad, latency_ms_total`.
Reconciliation: calls = 1 per valid_first/noop-first + 2 per retried
round; every assignment has exactly one authoring log entry with
`arm_by` and `dest_by`.

**Episode JSON top-level keys**: `meta` (seed, layout, allocator,
condition, prompt_version, scene, objects, started_utc), `metrics`,
`tasks` (life stories), `events`, `allocator` (stats + full decision log).

## 5. Inviolable rules (each is a scar from a real bug)

Physics and executive:
1. Set objects down at their TRUE rest height:
   `detach(place_xy=..., place_z=TABLE_H + spec['rest_z'] + 0.003)`.
   Wrong height buries the object and PhysX ejects it sideways.
2. The kinematic grasp preserves the EE-object lateral offset at attach.
3. Every entry script sets `args_cli.enable_cameras = True` before
   AppLauncher, and tick loops pass `render=True` while recording
   (`render=False` freezes the video though physics advances).
4. `ARMS[name]["pos"]` is a 3-tuple (x, y, z): index it, never 2-unpack.
5. Layouts keep every pick inside a capable arm's safe annulus
   (`PICK_INNER`: ur10 0.35 m, franka 0.25 m; outer 0.92 x reach); use
   `ycb_scene.validate_layout` / `sample_layout`. Rasters are a 2D slice
   at cube height and over-promise for tall objects and near bases.

Coordinator:
6. `waiting_on` is cleared when the predecessor COMPLETES; a FAILED
   predecessor fails its parent loudly (else the episode hangs forever).
7. `_blocked` (zone-wait counter) resets on claim and on abort (a stale
   counter once burned 4 attempts in 4 ticks).
8. Rule handover legs must make STRICT progress toward the destination
   (monotone distance; prevents pad ping-pong); nearest-to-destination
   progressing pad wins; never a pad the object already occupies
   (`PAD_SKIP_RADIUS`).

VLM loop:
9. Consult the model only when the decision signature (idle arms, ready
   task ids) changes; per-tick consulting = one network call per physics
   step = the run freezes.
10. After a decision is used, cache = `("consumed",)`, never None (None
    means model-failed -> rule, which once silently rule-allocated the
    rest of the round).
11. `task.dest` persists ONLY on validated success; a basket from a
    rejected decision must not stick.
12. The fallback floor is PATIENT: direct rescues or strictly-necessary
    handovers only; it waits if a capable arm is merely busy. The
    STANDALONE rule baseline stays greedy. Never merge the two behaviours.
13. Efficiency is measured, never vetoed (`unnecessary_pad` flag); the
    validator's mandate is safety, feasibility, liveness only.

Process:
14. Any wording change to any prompt text, or any state-field rename,
    bumps `PROMPT_VERSION`. After the experiment freeze, prompts and
    baseline behaviour do not change at all.
15. Core generalisations must default to cube behaviour when YCB data is
    absent; the cube demos are the regression suite and must pass
    unchanged.
16. Testable logic never lives in `run_*` scripts; tests import the REAL
    function, never a re-implementation (a paraphrased test once passed
    while the real code crashed).

## 6. Known issues and roadmap

Open: ur_e underperforms ur_w at mirror-identical picks (deterministic IK
stalls, e.g. identical residual 0.202 across retries). Do NOT fix blind;
the agreed next diagnostic is a parity probe (both URs to mirrored hover
points, residuals logged). Pending verification: post-fix YCB oracle run
(prediction 11/11), then first YCB vlm run. Build next, in order: market
allocator (importable module + harness), optimal allocator's first Isaac
run, consult-frame saving in the logger (condition B auditability),
`run_experiment.py` matrix runner + Isaac-free `analyze.py`, prompt
freeze, core data collection (5 allocators x 6 disruption profiles x N
seeds, paired worlds). Supervisor decisions pending: see
`ycb/ycb_proposal.md` (Q1-Q6). Batch-VLM is stretch scope behind a
calendar gate.

## 7. Glossary

- **condition A / B**: same VLM; A gets ground-truth JSON state, B gets
  the overhead camera image with object positions withheld.
- **D1-D4**: disruptions: new tasks / displaced objects / arm failure /
  natural-language priority command.
- **zones**: 4 quadrants + centre disc with mutual-exclusion locks;
  waiting is metered as `blocked_ticks`.
- **pads**: 5 exchange spots enabling handovers when no single arm
  reaches both endpoints of a task.
- **oracle**: the ground-truth category-to-basket table; used for
  scoring, for the rule baseline's destinations, and (in demos only) as
  the fallback destination resolver.
- **provenance**: `arm_by` / `dest_by` on every assignment; nothing
  assigns silently.
- **signature gate**: consult-on-state-change rule (see rule 9).
- **safe annulus**: the per-arm-type radial band where picks are
  IK-reliable (see rule 5).
- **paused world**: the sim does not step during model calls; latency is
  reported separately and seeds stay exactly paired across allocators.
- **delicate**: objects requiring force-controlled grasp (the banana);
  Franka-only via `can_grasp`, including every handover leg.

## 8. The checklist every change must pass

1. Read the file before editing; make the smallest diff that works.
2. `python3 -m py_compile` on everything touched.
3. A harness importing the REAL changed function, run locally (stub
   torch with numpy and fake scene/arm objects; patterns exist in the
   project history).
4. If core was touched: the cube regression must still pass on the
   server (`run_sorting_demo.py --headless`, expect 8/8).
5. If any prompt text or state field changed: `PROMPT_VERSION` bumped.
6. New metrics go into the episode JSON, not just prints.
7. Report `md5sum` of every changed file so copies can be verified
   across machines.
