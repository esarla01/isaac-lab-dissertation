# Project guide for AI coding assistants

MSc dissertation codebase (Imperial College London): "From Rules to
Reasoning: Benchmarking Rule-Based, Optimization-Based, and Vision-Language
Task Allocation in a Heterogeneous Four-Arm Cell." Read this file fully
before proposing changes. Sections: what the project is, how to run it,
the code map, key interfaces, inviolable rules, current state and roadmap,
glossary, and the checklist every change must pass.

Updated 2026-07-25 to the locked scope (version v20260725b). The
authoritative scope document is Erin's PDF (E1-E6, M1-M12, D1-D5, H1-H6);
this file describes the code as it exists.

## 1. What this project is

A simulated robot cell (NVIDIA Isaac Lab, Isaac Sim 5.1, headless on a
Brev L40S server) with four arms around one table: two UR10s on east/west
(reach 1.30 m, grasp span 0.14 m, payload 10 kg) and two Frankas on
north/south (0.855 m, 0.08 m, 3 kg, force control, delicate_ok). Eleven
YCB objects are sorted into three category baskets under zone locks, pad
exclusivity, and relay handovers.

The thesis compares FOUR allocator columns under ONE identical sequential
protocol on identical worlds, plus one reference number:

| column | CLI name | status |
|---|---|---|
| B1 rule baseline | `b1` (alias `oracle`) | built, validated (11/11, makespan 2710 on seed 0 designed) |
| B2 Hungarian matcher | `b2` (alias `opt`) | built, validated (11/11, makespan 3353; solver verify 23/23) |
| VLM condition A (Text) | `vlm1` | built, validated (11/11 model-authored) |
| VLM condition V (Text+Image) | `vlm2` | built 2026-07-25, shakeout pending |
| analytical makespan lower bound | (analyze.py, to build) | reference only, never "optimal" |

CLI names live in ONE place, ycb/cli_names.py, imported by both runners;
bare "vlm" is rejected (ambiguous). Outputs auto-name themselves
`<alloc>_<date>_<time>.{json,mp4}`; `--out-name` overrides (the matrix
runner uses that for resumability). NOTE: `b2` before 2026-07-25 meant a
retired contention allocator (now deleted); in any episode JSON from this
era onward, b2 is the Hungarian matcher.

Retired: condition B (image, positions withheld): redundant with A-vs-V,
removed from code 2026-07-25, its shakeout episodes are characterisation
material only. The old "contention-aware B2" (`make_contention_aware_
allocate` in tasks.py) is RETIRED and not reachable from any CLI; the
thesis's B2 is the Hungarian matcher. Do not reconnect either.

Two co-equal axes: capability-heterogeneity adaptation and disruption
handling. Framing is pre-registered characterisation, NOT assumed VLM
wins: where classical suffices / where the VLM adds value / what it costs.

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
python3 -m py_compile $(find . -name "*.py")            # the compile gate
md5sum -c MANIFEST_v1.txt                               # transfer ritual (35/35 OK)
python3 experiments/cubes/run_sorting_demo.py --headless   # cube regression (must stay 8/8)
python3 ycb/run_ycb_sort.py --headless --record            # full YCB episode, b1
python3 ycb/run_ycb_sort.py --headless --allocator b2      # Hungarian
python3 ycb/run_ycb_sort.py --headless --record --allocator vlm2   # VLM Text+Image
python3 ycb/run_ycb_sort.py --headless --layout seeded --seed N    # generated world
python3 run_experiment.py --seeds ... --allocators ... --profiles ... --reps N [--dry]
python3 analysis/verify_contention.py out/episode_X.json   # ledger replay (Isaac-free)
```

VLM mode needs the DashScope international compatible-mode endpoint
(`qwen-vl-max`); the environment variables it reads are defined at the top
of `vlm_allocator.py`, and they die with the shell: re-export per session.
VLM episodes are ~10 min wall-clock (freeze-time inference: the sim pauses
during model calls), classical ~2 min. Every run writes
`out/episode_*.json` (the audit trail) and, with --record, an MP4.
PROMPT_VERSION is 2026-07-25b; the freeze happens before the matrix.

## 3. Code map (file, job, and how freely you may touch it)

```
fourarm/
  run_experiment.py            matrix runner (subprocess per cell, resumable)
  MANIFEST_v1.txt              md5 ledger of every .py
  CHANGES_*.md                 version changelog ledger
  core/cell/cell_config.py     every constant; OBJECT_SPECS; can_grasp     careful: everything reads it
  core/cell/scene_cfg.py       Isaac scene: table, arms, overhead camera   frozen unless bug
  core/cell/arms.py            L1: Arm IK + grasp; Cell tick + D1 odometer careful: physics scars
  core/cell/locks.py           zone mutexes + inbound + ledger             frozen unless bug
  core/cell/zones.py           ZoneMap raster queries, pad validation      frozen unless bug
  core/cell/reachability/      gen_reachability.py + rasters/*.npz         frozen; regen only if bases change
  core/control/tasks.py        L2 Coordinator + B1 rule allocator + router careful: the heart
  core/control/disruptions.py  disruption engine (spawn/displace/disable/priority, profiles)
  core/decision/optimal_allocator.py  B2 Hungarian + brute-force verify    safe
  core/decision/state_builder.py      state JSON + prompts A/V + PROMPT_VERSION   version-bump on ANY wording change
  core/decision/vlm_allocator.py      guarded VLM loop: gate, validate, retry, floor   careful: most scars here
  instrumentation/episode_logger.py   schema-v2 audit JSON                 extend, never remove fields
  instrumentation/recorder.py         video                                frozen
  analysis/verify_contention.py       contention ledger replay             safe; template for analyze.py
  ycb/ycb_objects.py           REGISTRY: the ONE file to edit for objects
  ycb/ycb_scene.py             baskets, pool, layout sampler + validators  safe
  ycb/run_ycb_sort.py          THE episode runner                          assembly only: no logic here
  ycb/run_ycb_probe*.py        one-shot asset measurement tools            done; archive candidates
  experiments/cubes/           8-cube regression                           do not modify; must pass unchanged
  run_smoke_test / run_layer2_test / run_layer3_test / run_state_tracer
                               historical layer scaffolding                archive candidates
```

Boundary: core knows about objects in general; only `ycb/` knows these
eleven. The registry publishes facts into `cell_config.OBJECT_SPECS` at
pool-build time; `can_grasp`, the state builder, and set-down read from
there. Spawn POSITIONS are episode facts: layout sampler or designed dict,
never the registry. Note one layering wrinkle: B1 physically lives in
`tasks.py`, so decision modules import from control; extraction to
`core/decision/rule_based.py` is planned post-matrix.

## 4. Key interfaces (copy these, do not guess)

**The allocator slot** (B1, B2, VLM are drop-ins):
```python
allocate(task, obj_xy, idle_arms, zonemap) -> (arm_name|None, (x, y)|None, subtask|None)
```
Return a handover by returning the FIRST leg's arm, the pad position as
target, and a new `Task` for that leg as `subtask`; the coordinator parks
the parent with `waiting_on`. Second relay legs are NEW tasks assigned by
a future round, never pre-committed.

**Task fields** (`tasks.Task`): `id, obj, dest, waiting_on, claimed, done,
failed, attempts, dest_by, submit_tick, claim_tick, done_tick`.
Provenance values: `given | model | oracle | rule`.

**The model must answer ONLY this JSON** (see `state_builder.SYSTEM_PROMPT`):
```json
{"task_id": <int or -1>, "arm": "<name or null>", "via_pad": "<pad or null>",
 "basket": "<basket or null>", "regions": ["<zone>", "<zone>"],
 "reason": "<one sentence>"}
```
`task_id: -1` is a deliberate noop (waiting is legal). The model returns
CHOICES only, never coordinates; execution reads ground truth in ALL
conditions. Conditions: A = full text; V = the byte-identical text plus
the overhead frame. The raw camera renders east-up but grab_frame_b64
rotates the frame 90 deg CW, so the model ALWAYS receives a north-up,
east-right image matching the text's map convention (stated in the shared
system prompt). Any other condition string raises ValueError. Scene
legibility (2026-07-25): basket tiles span to their walls and walls carry
the category colour; every exchange pad has a white visual-only marker
tile (no collision anywhere in these).

**VLM stats keys** (must always reconcile with the decision log):
`calls, valid_first, valid_after_feedback, fallback, noop, errors,
rule_assigned, oracle_resolved, unnecessary_pad, region_mismatches,
latency_ms_total`. Every assignment has exactly one authoring log entry
with `arm_by` and `dest_by`.

**Episode JSON top-level keys**: `meta` (seed, layout, allocator,
condition, prompt_version, scene, verdict), `summary`, `objects`,
`per_arm` (completed_legs, blocked_ticks, travel_m), `tasks`, `events`,
`locks` (by_zone + ledger), `metrics` (incl. travel_m_total), `allocator`
(stats + decision log with B2 cost matrices and VLM reasons).

## 5. Inviolable rules (each is a scar from a real bug)

Physics and executive:
1. Set objects down at their TRUE rest height:
   `detach(place_xy=..., place_z=TABLE_H + spec['rest_z'] + 0.003)`.
   Wrong height buries the object and PhysX ejects it sideways.
2. The kinematic grasp preserves the EE-object lateral offset at attach.
3. Every entry script sets `args_cli.enable_cameras = True` before
   AppLauncher, and tick loops pass `render=True` while recording
   (`render=False` freezes the video though physics advances). The sort
   runner renders every 4th tick even without --record (camera freshness
   for condition V).
4. `ARMS[name]["pos"]` is a 3-tuple (x, y, z): index it, never 2-unpack.
5. Layouts keep every pick inside a capable arm's safe annulus
   (`PICK_INNER`: ur10 0.35 m, franka 0.25 m; outer 0.92 x reach); use
   `ycb_scene.validate_layout` / `sample_layout`. Rasters are a 2D slice
   at cube height and over-promise for tall objects and near bases.
   Layout coordinates are proposals until validated against the raster.

Coordinator:
6. `waiting_on` is cleared when the predecessor COMPLETES; a FAILED
   predecessor fails its parent loudly (else the episode hangs forever).
7. `_blocked` (zone-wait counter) resets on claim and on abort.
8. Rule handover legs make STRICT progress toward the destination
   (monotone distance; prevents pad ping-pong); nearest-to-destination
   progressing pad wins; never a pad the object already occupies
   (`PAD_SKIP_RADIUS`).

VLM loop:
9. Consult the model only when the decision signature (idle arms, ready
   task ids) changes; per-tick consulting freezes the run.
10. After a decision is used, cache = `("consumed",)`, never None.
11. `task.dest` persists ONLY on validated success; a basket from a
    rejected decision must not stick.
12. The fallback floor is PATIENT: direct rescues or strictly-necessary
    handovers only; it waits if a capable arm is merely busy. The
    STANDALONE rule baseline stays greedy. Never merge the two behaviours.
13. Efficiency is measured, never vetoed; the validator's mandate is
    safety, feasibility, liveness only. Feedback strings are categorical
    and never contain coordinates.

Process:
14. Any wording change to any prompt text, or any state-field rename,
    bumps `PROMPT_VERSION`. After the experiment freeze, prompts and
    baseline behaviour do not change at all.
15. Core generalisations default to cube behaviour when YCB data is
    absent; the cube demos are the regression suite and must pass
    unchanged (8/8).
16. Testable logic never lives in `run_*` scripts; tests import the REAL
    function, never a re-implementation.
17. No em dashes anywhere, code comments included. Deliver changed files
    with destination paths and md5s; regenerate MANIFEST_v1.txt.
18. Debug only from actual terminal or JSON evidence; when data
    contradicts a story, retract the story (precedents: latency myth,
    B1 burst self-contention).

## 6. Current state and roadmap (2026-07-25)

Validated (seed 0, designed layout, post-settling): B1 11/11 makespan 2710
blocked 799; B2 11/11 makespan 3353 blocked 322, solver verify 23/23,
pad-cascade finding documented; VLM-A 11/11 fully model-authored, regions
22/23. Structural contention floor verified on 5 episodes. Banana is
delicate=True Franka-only (in code since before 07-19; PDF agrees).

Build queue (exact order): (1) DONE banana resolution; (2) DONE condition
V + D1 travel logging; (3) seeded gates: py-spy diagnosis of the seeded-
layout hang, sampler route-existence validation, fallback-margin fix,
runner timeout/heartbeat/summary (vlm condition passthrough DONE via
vlm1/vlm2 names, 2026-07-25); (4) scenario generators for E2/E3/E4 (spec-check every
layout against the raster); (5) E5 degraded-gripper disruption + profile;
(6) E6 anomaly prop spawner (unregistered object, absent from all
structured state); (7) analyze.py (Isaac-free: M1-M12, D1-D5, the bound,
provenance conditioning); (8) perception floor test, prompt freeze, dry
run, then E1-E6.

Known open issues: seeded-layout hang (gates E1-E4; py-spy stack pending);
sampler validates pick-reachability but not route-existence; fallback
placement accepts negative margin silently.

## 7. Glossary

- **condition A / V**: same VLM; A gets the ground-truth JSON state as
  text; V gets the byte-identical text PLUS the overhead camera frame.
  The image is the ONLY difference (E6 fairness). Condition B retired.
- **disruptions**: engine events spawn / displace / disable / priority
  (legacy code names D1-D4 inside disruptions.py) plus the planned
  persistent degraded-gripper type for E5. NOTE the name collision: the
  scope PDF's D1-D5 are DIAGNOSTIC METRICS (D1 travel distance, D2
  first-pass validity, D3 fallback rate, D4 model-authored rate, D5
  region accuracy), unrelated to the engine's event codes. In writing,
  qualify which namespace you mean.
- **zones**: 4 quadrants + centre disc with mutual-exclusion locks;
  waiting is metered as `blocked_ticks`.
- **pads**: 5 exchange spots in cell_config (center, reachable by all
  four arms, + 4 corner pads each in one UR/Franka overlap), single-object
  exclusivity, enabling handovers when no single arm reaches both
  endpoints.
- **oracle**: (a) a legacy CLI alias for `b1` (canonical names are
  b1/b2/vlm1/vlm2 since 2026-07-25, see ycb/cli_names.py), and (b) the
  ground-truth category-to-basket table used for scoring and for floor
  destinations. Never read "oracle" as "optimal reference"; the optimal
  reference is the analytical lower bound.
- **provenance**: `arm_by` / `dest_by` on every assignment; nothing
  assigns silently; all VLM claims are provenance-conditioned.
- **signature gate**: consult-on-state-change rule (see rule 9).
- **safe annulus**: the per-arm-type radial band where picks are
  IK-reliable (see rule 5).
- **freeze-time inference**: the sim does not step during model calls;
  all in-sim metrics are latency-independent; latency is wall-clock only.
- **delicate**: objects requiring force-controlled grasp (banana, bowl);
  Franka-only via `can_grasp`, including every handover leg.
- **travel_m / D1**: per-arm EE path length, accumulated every Cell.tick,
  reported in per_arm and as metrics.travel_m_total.

## 8. The checklist every change must pass

1. Consult Erin BEFORE changing any file; explanation before code.
2. Read the file before editing; make the smallest diff that works.
3. `python3 -m py_compile` on everything touched.
4. A harness importing the REAL changed function, run locally (stub
   torch with numpy and fake scene/arm objects; patterns exist in
   harness/).
5. If core was touched: the cube regression must still pass on the
   server (`experiments/cubes/run_sorting_demo.py --headless`, 8/8).
6. If any prompt text or state field changed: `PROMPT_VERSION` bumped.
7. New metrics go into the episode JSON, not just prints; getattr-guard
   new attributes. THE LOGGING CONTRACT IS LOCKED (LOGGING_SCHEMA.md,
   2026-07-26): additive only, never rename or remove a field; any
   addition bumps meta.schema_version, updates LOGGING_SCHEMA.md, and
   adds a check to harness/h_logging_lock.py. Locked files:
   instrumentation/episode_logger.py, the log/stats/audit parts of
   core/decision/vlm_allocator.py, Metrics + event() in
   core/control/tasks.py, analysis/trace_episode.py.
8. Report `md5sum` of every changed file and regenerate MANIFEST_v1.txt.

## Appendix: Layer 1 documentation lineage (from the retired README-3)

The whole controller is the official Isaac Lab differential-IK tutorial
applied four times; the two arm types are exactly the tutorial's two
supported robots, so every line checks against real documentation
(tutorial 05_controllers/run_diff_ik). The ONE addition over the tutorial
(flagged in arms.py): the PhysX Jacobian is world-frame and our bases are
yawed, so the Jacobian is rotated into the base frame first. Scoping
decisions stated in the thesis: no grippers or contact physics (kinematic
attach/detach), stock UR10 stands in for UR10e, deconfliction is Layer 2
zone locks, objects pre-spawn in a parked pool and teleport in. Tuning
knob if IK is slow or jittery near singular poses: `lambda_val` in
`DifferentialIKControllerCfg.ik_params`.
