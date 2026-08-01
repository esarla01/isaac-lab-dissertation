# Handoff: four-arm heterogeneous sorting cell, state as of 2026-07-31 (evening)

Successor document to `claude/status-2026-07-31-allocator-review-and-scope-v5.md`.
That document is still correct on scope and on the allocator-comparability
discussion. This one supersedes it on **timing calibration**, **layout
findings**, and **the buffer/look-ahead question**, all of which moved after
it was written. Where the two disagree, this document is newer.

Read Section 0 first. Everything else is reference.

This document ships inside **`fourarm_v20260731a.zip`** as
`docs/handoff-2026-07-31-timing-layouts-and-buffer.md`. Section 3.0 describes
that archive: what is in it, what is not, how it was verified, and how to
install it.

---

## 0. Working rules (non-negotiable, carried across all sessions)

These are the user's standing instructions. Violating them has caused real
rework in past sessions.

1. **Explain the approach before writing any code.**
2. **Consult and get approval before modifying files.** No unilateral edits.
3. **Deliver individual files** with the full path and an md5 hash, one at a
   time, not as a bundle. A past session delivered many changes at once and
   was told: "You made so many changes together all of a sudden. Is it not
   possible to build up on the previous version of the project step by step?"
4. **Harnesses must import the real project code.** Never reimplement logic
   inside a test.
5. **Debug only from evidence the user explicitly pastes** (actual terminal
   output or episode JSON). Do not speculate about what the code did.
6. **No em dashes anywhere**, code comments included.
7. **Propose a plan with substeps and priorities before starting.**
8. **New metrics go into the episode JSON**, not just prints. Guard new
   attributes with `getattr`.
9. **Never oversell.** Negative results are findings and should be reported
   as such.
10. **Give the terminal commands for every action** the user is asked to take.
11. **`QWEN_API_KEY` is read from the environment and is never stored in code.**
12. When the user asks for a simplified explanation, use plain language with
    concrete numbers taken from real logs.

Context: Erin, MSc Robotics, Imperial College London. Supervisor Dr. Dandan
Zhang. Dissertation benchmarks task allocators in a heterogeneous four-arm
Isaac Lab sorting cell. Hardware: Brev cloud server, NVIDIA L40S, Isaac Sim
5.1 headless. `SIM_DT = 1/120`.

---

## 1. The research question in one paragraph

The cell sorts YCB objects into category baskets using four arms of two
types (two Franka, two UR10) with different grasp envelopes, payloads and
speeds. A validator enforces safety, feasibility and liveness; efficiency is
never vetoed. The question is whether a vision-language model can allocate
tasks in this cell, decomposed into competences: does it know the
constraints, does it apply them, and does it choose well among legal options.
Classical allocators (rule-based, Hungarian, random) provide the reference
columns. Metrics are recorded in two layers: PROPOSED (what the model said,
before the validator) and EXECUTED (what the cell actually did). Inference
runs under freeze-time, meaning the sim pauses during model calls, so in-sim
metrics are latency-independent.

Taxonomy position: the problem is XD [ST-SR-TA] under Gerkey and Matarić
2004 plus the Korsah et al. 2013 interdependence axis. Every method
evaluated is ND [ST-SR-IA] iterated. Graham 1966 gives the classical anchor:
work-conserving list scheduling is within a factor of two of optimal
makespan.

---

## 2. Scope status

- **Authoritative saved scope: `claude/scope-v4-2026-07-29.md`.**
- A **revision 5** draft exists (pasted in chat 2026-07-31, never saved).
  It reframes two competences into three (acquisition, application,
  judgement), adds a VLM-scores + Hungarian hybrid column, renames columns to
  random-legal / greedy / Hungarian, and recasts the cell as class-based
  capability (2 + 2) so scarcity is emergent rather than authored.
- **v5 review never happened.** Four clarifying questions remain unanswered
  and gate everything downstream. They are listed verbatim in
  `claude/status-2026-07-31-allocator-review-and-scope-v5.md` Section 1. The
  two that matter most: (a) does "greedy" mean b1 or b1g, and (b) is
  capability class visible in the overhead image, because the anonymised
  condition is unmeasurable if it is not.
- Scope revision 4 has still not been sent to Dr. Zhang. The basket
  reachability question should go to her as a separate ask.

---

## 3. Codebase

### 3.0 The accompanying archive: `fourarm_v20260731a.zip`

This handoff ships with a **complete, current snapshot** of the codebase.
Until now the code was delivered as `fourarm_v20260729a.zip` (md5
`5614045ec064221267b9bf6d515efc5d`) plus ten individually-delivered files on
top of it. The new archive folds those loose files in, so there is one thing
to install instead of eleven.

**Layout of the archive**

```
fourarm_v20260731a/
  MANIFEST_v20260731a.txt   every file with its md5, plus the harness result
  fourarm/                  the project itself (run everything from here)
  harness/                  20 harnesses, all passing
  scope/                    scope v2, scope v4, allocator specifications
  docs/                     this handoff document
```

**Verification performed before packing.** The ten files listed in Section
3.2 were hashed inside the archive and match the md5s recorded when each was
delivered, digit for digit. All **20 harnesses were then executed and all 20
printed ALL PASS**. The result is recorded at the bottom of
`MANIFEST_v20260731a.txt`. The harnesses import the real project modules, so
this also confirms the tree is internally consistent and not a mix of
versions.

**What is deliberately NOT in the archive**

- `__pycache__` directories and `.pyc` files, stripped so no stale bytecode
  can shadow a newer source file.
- The `steps/` scratch tree from the step-by-step deliveries, and
  `patch3.py`. These were working scaffolding, superseded by the merged tree.
- Episode JSON, captured frames and any `out/` directory. Results are the
  user's, not the code's.
- The older zips (`v20260728g`, `v20260728h`, `v20260729a`). The user already
  holds those; they are the rollback path if anything below goes wrong.
- **No API key.** `QWEN_API_KEY` is read from the environment, as always.

**Install**

```bash
unzip fourarm_v20260731a.zip
cd fourarm_v20260731a
md5sum -c <(awk '/^[0-9a-f]{32}  /{print}' MANIFEST_v20260731a.txt)   # optional
cd harness && for f in h_*.py; do python3 "$f" | tail -1; done        # expect 20x ALL PASS
```

Then point the Isaac runs at `fourarm_v20260731a/fourarm/`. Keep the previous
tree until the two-minute Isaac regression gate
(`experiments/cubes/run_sorting_demo.py`, must print 8/8) has passed against
the new one, because that gate is the only check the offline harnesses cannot
perform.

**One caveat on authority.** The user's machine remains the source of truth.
This archive is assembled from the verification copies held in the session
workspace. Those copies match the delivered hashes exactly, but if any file
was edited locally after delivery and that edit was never sent back, the
archive will not contain it. Diff before overwriting anything the user has
touched by hand.

Most recent full delivery before this one: **fourarm_v20260729a.zip**
(md5 `5614045ec064221267b9bf6d515efc5d`), 18 harnesses. The current archive
supersedes it and carries 20.

### 3.1 Architecture

Four layers. Per round the data flows: snapshot (`state_builder`) to
allocator proposal (task, arm, via_pad) to validator (capability, reach,
route) to Coordinator (reserves zones and pads) to arms executing under
locks, with the logger recording throughout.

- **Entry points.** `run_experiment.py` runs the matrix (seeds x allocators
  x profiles x reps, subprocess per cell) and calls `ycb/run_ycb_sort.py`,
  which is THE episode runner. `experiments/cubes/run_sorting_demo.py` is the
  two-minute Isaac regression gate and must print 8/8. Never touch it.
- **Scene.** `core/cell/scene_cfg.py` (table, four arms, overhead camera),
  `ycb/ycb_scene.py` (layout, baskets), `ycb/ycb_objects.py` (object specs
  and capability flags), `ycb/layouts.py` (named layouts and casts).
- **Single source of truth: `core/cell/cell_config.py`.** Arms, grasp
  envelopes, zones, pads, `can_grasp`, and the calibrated `TIMING` block.
  Imported by nearly everything. Do not split it.
- **Execution (L1).** `core/cell/arms.py`: Arm wrappers (differential-IK
  servoing, kinematic grasp and set-down), the Cell tick loop, the D1 travel
  odometer.
- **Coordination (L2).** `core/control/tasks.py`, the largest module. The
  Coordinator owns the task pool, allocation rounds, zone locks
  (`locks.py`), pad exclusivity, relay legs (`waiting_on`) and
  unallocatable-task detection. Reachability truth is `zones.py` over
  pre-generated per-arm rasters. `disruptions.py` implements D2 displace and
  D3 disable.
- **Decision (L3), three interchangeable heads.** b1 is
  `rule_based_allocate`, physically inside `tasks.py`, plus the pad router
  the other heads reuse. b2 is `core/decision/optimal_allocator.py` (CLI name
  `opt`), a per-round Hungarian over route costs with a brute-force
  cross-check every replan. The VLM head is
  `core/decision/vlm_allocator.py`, fed by `state_builder.py`, with consult
  on state change, one feedback retry, a rule floor and provenance stamps.
  A fourth head, `core/decision/random_allocator.py`, is the random
  greedy-matching floor.
- **Instrumentation (L4), Isaac-free by design.**
  `instrumentation/episode_logger.py` writes schema-v2 JSON;
  `analysis/verify_contention.py` replays the lock ledger offline and is the
  template for the still-unbuilt `analyze.py`.

### 3.2 Files changed or added since the 07-29 zip (all folded into the new archive)

| Path | md5 | What changed |
|---|---|---|
| `fourarm/core/cell/cell_config.py` | `73d10823714c3cf8aab90c81eec1df68` | `import math`, refitted `TIMING`, `leg_cost()`, `route_m()` |
| `fourarm/core/control/tasks.py` | `54d1589278c6b4772d6b4ca91ac4fa24` | Task gains `exec_start_tick`, `travel_leg_m`, `_travel_at_claim`, `blocked_ticks` |
| `fourarm/core/decision/optimal_allocator.py` | `23db28ee1456d7957e84eb030eec4e65` | `best_matching_minimax()`, estimate mode prices full round trip |
| `fourarm/core/decision/random_allocator.py` | `5e7d281bdfd1203a61b829ccbaa35d79` | Random greedy matching over shuffled tasks |
| `fourarm/analysis/calibrate_timing.py` | `f27541e2b09e1e49987060255478da77` | Per-task fit with guards |
| `fourarm/analysis/layout_audit.py` | `0833b273cbb0ec36cfa05951401f7842` | Per-object feasible-arm census, A1 to A6 summary |
| `fourarm/analysis/buffer_value.py` | `429d02c6648b66a46cdac075047f4fef` | Upper-bound value of an availability buffer |
| `fourarm/ycb/ycb_objects.py` | `f82994b487230d0c2ab9849d5c8babbf` | Adds `soup_can2`, `gelatin_box2`, `power_drill2`, `power_drill3` at the END |
| `fourarm/ycb/layouts.py` | `e00cc29c2b56f2c24486e4c954e94ced` | `L6_DECISION_RICH`, `L7_ABUNDANT`, `LAYOUT_CASTS`, `cast_for()` |
| `fourarm/ycb/run_ycb_sort.py` | `a0684604a42f9b77c417c6b540c5987e` | All registry layouts, `--timing`, `--b2-objective`, `--b2-contention`, `--eligible-arms`, `--allocator random` |

New harnesses since the zip: `h_random_valid.py`, `h_timing.py`,
`h_timing_table.py`, `h_leg_travel.py`, `h_eligible_arms.py`.

Duplicate objects were appended at the END of the `YCB` dict on purpose: the
runner casts `list(YCB)[:--objects]`, so adding entries cannot change which
objects any existing layout spawns. Their physics facts were verified
byte-identical to the originals (an earlier attempt wrote them from memory
and was caught by an explicit field-equality check). Each carries a
distinguishing `tint` following the `mug2` precedent, so condition V does
not face identical objects.

### 3.3 Runner flags

- `--allocator random`: random greedy matching over shuffled ready tasks,
  feasibility delegated to the real `rule_based_allocate` with single-arm
  lists, so zero legality errors by construction, deterministic
  state-keyed seeding.
- `--timing distance|estimate`: distance is byte-identical to every b2
  episode recorded before 2026-07-29; estimate prices the matrix in ticks via
  `leg_cost`, with the relay second leg priced at the cheapest capable
  finisher.
- `--b2-objective minisum|minimax`: minimax by exhaustive enumeration, exact
  at four arms.
- `--b2-contention <lambda>`: default 0.0, the contention-blind baseline.
- `--eligible-arms`: prompt ablation, see Section 5.1.
- Every mode is stamped in episode meta and allocator stats, so no episode
  can be mislabelled.

### 3.4 Known hazards in the tree

1. **`--allocator b2` is a trap.** In both runners it wires the RETIRED
   contention design (`make_contention_aware_allocate`), not the real
   Hungarian (`opt`). One typo away from silently corrupting a matrix cell.
   Defuse before any matrix run. This is the single most dangerous item in
   the repository.
2. `run_layer3_test.py` crashes: it calls `build_prompt(state, "B")` and
   condition B is retired. One-word fix or archive it.
3. Dead code: `zones.pixel_to_world`, a depth note in `scene_cfg`, stale
   condition-B comments in `zones`, `ycb_objects` and `ycb_scene`.
4. The CLI name `oracle` for b1 misleads, since it reads as an optimal
   reference. Rename to `b1` with a hidden alias, after the matrix.
5. Layering wrinkle: decision modules import FROM `tasks.py` because b1
   lives there. Extracting `rule_based.py` is a post-matrix cleanup.
6. **Open defect: the `eligible_arms` R3 relay contradiction.** In
   `eligible_arms` mode a relay-requiring task has an empty list, so rule R3
   ("the arm must appear in eligible_arms") forbids every arm while R5
   demands a pad leg. The prompt wording needs fixing.

---

## 4. Calibration and reference numbers

### 4.1 The timing model (supersedes the numbers in the 07-31 status doc)

`cost = ticks_per_m x distance + fixed_ticks`, fitted per arm type.

```
TIMING = {
    "franka": {"ticks_per_m": 97.2, "fixed_ticks": 314.2},
    "ur10":   {"ticks_per_m": 70.4, "fixed_ticks": 82.9},
}
```

Implied end-effector speeds: UR10 1.70 m/s, Franka 1.23 m/s.

The earlier per-episode fit (franka 69.8 / 335.8, ur10 19.0 / 209.1) recorded
in `claude/status-2026-07-31-allocator-review-and-scope-v5.md` is
**superseded**. It was wrong for three compounding reasons, each found and
fixed in turn:

1. The first fit implied 6.3 m/s for a UR because distance was aggregated
   per episode while time was per task.
2. Blocked time was being counted as slow motion. One task read 270 ticks/m
   and then 115 ticks/m after subtracting 428 blocked ticks.
3. The formula priced only up to placement, but `done_tick` is stamped in
   `_go_home` **on arrival home**, not at placement. Zone locks release at
   that same moment.

The per-task fit uses `moving = (done_tick - exec_start_tick) -
blocked_ticks` against the predictor `travel_leg_m`, one row per task.
`calibrate_timing.py` refuses to publish if any coefficient is non-positive,
if a type has fewer than eight tasks, or if the implied speed leaves
[0.15, 4.0] m/s.

**Correct interpretation of the coefficients:** the Franka is only 1.38x
slower per metre but 3.8x more expensive per task. It is slow at picking up,
not at carrying.

Refit after any controller change. Measured effect of adopting the model: b2
on L6 went 3125 to 2615, travel 45.17 m to 42.96 m, idle fraction 0.481 to
0.381, which moved b2 from worst of four columns to second.

### 4.2 Cell geometry facts worth memorising

- Basket reachability: food at (-0.70, 0.50) by `ur_w` and `franka_n`;
  kitchenware at (0.70, 0.50) by `ur_e` and `franka_n`; tools at
  (-0.70, -0.50) by `ur_w` and `franka_s`. Each basket is reachable by
  exactly two arms, so **2.0 is the structural ceiling on feasible arms per
  object**.
- `HOME_XY` is not the arm base. Each arm parks about 0.30 m inward.
- Arm state machine: claim, TO_PICK, DESCEND, ATTACH, LIFT, TO_PLACE, LOWER,
  RELEASE, RETREAT, GO_HOME, PRE_TUCK, SETTLING, IDLE.

### 4.3 Episode reference numbers

L6 decision-rich, seed 0:

| Column | Makespan (ticks) |
|---|---|
| Enumeration lower bound (prototype) | 1322 |
| b1 rule-based | 2481 |
| b2 estimate timing | 2615 |
| random greedy matching | 2850 |
| b2 distance timing | 3125 |

b2-distance falling below the random floor is a reportable finding.

L7 abundant, same seeds: b1 6152, b2 8001, random 12000 (hit the tick cap).
See Section 5.4.

### 4.4 Determinism

Classical allocators are deterministic and designed layouts are frozen, so
classical "repetitions" on one layout are duplicates. **Vary layouts, not
repetitions; pair over layouts.**

---

## 5. Concerns explored and their resolutions

This section is the reason the document exists. Several plausible design
directions were tested and closed on evidence. Do not reopen them without
new evidence.

### 5.1 Why the VLM performed poorly, and the eligible_arms ablation

The model must join three tables (object properties, arm capabilities, arm
reachability) and compare numbers to decide legality. `reach_ok_arms` in the
state JSON reads as an allowlist, which invites the model to treat
reachability as sufficient.

The `eligible_arms` ablation precomputes the legal set and hands it over.
Result: capability rejections fell from 9 / 6 / 7 to 3, while **makespan was
unchanged at 2637**. That dissociation (constraint compliance improves,
outcome does not) is the core VLM finding so far.

One correction on the record: an earlier claim that "21 of 21 rejections
were attributable to the model" was overstated evidence.
`analysis/input_audit.py` was never updated to know the `eligible_arms`
field exists.

### 5.2 The cell offered almost no allocation choice

Measured on the designed layout: **mean 1.09 capable-and-reaching arms per
object**, and **0 of 11 objects with a real choice**. b2 rounds were
observed with four arms idle and exactly one feasible pairing.

This retroactively explains three earlier puzzles: minimax was inert, the
random allocator reproduced b1 tick for tick, and Text and Text+Image
produced identical executions. There was nothing to decide.

This finding motivated L6 (decision-rich) and the object duplicates.

### 5.3 The availability buffer, or look-ahead, is closed on evidence

The user's hypothesis: since arms rarely become idle on exactly the same
tick, treating an arm that is 5 ticks from idle the same as one that is 2000
ticks from idle wastes opportunities. A 2 to 3 second look-ahead buffer would
let the allocator wait for a better arm.

It was tested and rejected **four independent times**:

1. The capability census: mean 1.09 feasible arms, so usually there is no
   better arm to wait for.
2. The idle-versus-feasible histogram: rounds with four idle arms and one
   feasible pairing.
3. `analysis/buffer_value.py` on L6: **2 opportunities across 148 tasks,
   worth 299 ticks total**, which is about one fifth of the 160-tick
   makespan noise floor.
4. `buffer_value.py` on L7 abundant, the choice-rich regime built
   specifically to give the buffer its best chance: **zero opportunities**.

`buffer_value.py` is deliberately a generous upper bound. It assumes the
buffer picks the better arm every time, charges only the wait and ignores
knock-on effects on later rounds. That asymmetry is the point: a near-zero
result is conclusive, a large result would have been merely suggestive. The
tool exists to kill the idea cheaply.

**Write this up as a negative result. Do not build the buffer.**

### 5.4 L7 abundant is pathological, and why

L7 was built by maximising how many arms *could* do each task. Audit: mean
feasible arms 1.80, 8 of 10 objects with choice, median cost spread 313
ticks, 0 relays, 0 traps, chance legality 0.45. It then ran two to four times
slower than L6 across all three columns.

Cause: **`ur_w` is the cheapest arm for all eight choice objects.** Eight of
ten tasks queue on one arm while three sit idle. The layout maximised the
number of arms that *could* act and never checked how many were ever
*preferred*.

### 5.5 The structural finding: a Franka can never be cost-optimal

With the calibrated coefficients, for a Franka to beat a UR you need

```
97.2 x p_franka + 314.2  <  70.4 x p_ur + 82.9
```

Even at a short 1.5 m Franka route, the UR would have to travel more than
5.3 m to lose. The table is 2.8 m across. It cannot happen.

Consequences:

- "Cheapest arm" is not a decision in this cell. It is a lookup keyed on
  category: food and tools to `ur_w`, kitchenware to `ur_e`.
- This explains why b1 beats b2 (2481 vs 3125). b1 sometimes picks a Franka
  by accident of geometry, which spreads load. b2 deliberately picks the
  cheapest arm every time, and so deliberately serialises.
- **Good allocation in this cell is not "pick the cheapest arm". It is
  "accept a slower arm to avoid queueing behind the fast one".** The
  dissertation's claim is therefore load balancing under scarcity, which is
  sharper than the claim it started with.
- Because the 3.67x-class speed ratio carries zero legality content, speed
  heterogeneity is a **pure judgement axis**, which is exactly what the v5
  class-based cell framing wants.

Recommendation taken: keep L6 as the working layout, retire L7 as built,
keep the duplicate objects and the cast machinery (they cost nothing and a
future L8 will need them).

### 5.6 Allocator comparability axes (from the 07-31 review, still current)

Rows by information and commitment: L1 local-sequential {b1}; L2
global-sequential {random, b1g, vlm1 and its ablations}; L3 global-joint
{b2, vlm-batch}. **Principle adopted: every treatment column needs a
same-row peer; full factoriality is not required.** vlm1's peers are b1g and
random, not b1 (which is a practical bar only, and must be labelled as such)
and not b2 (different commitment class).

Six asymmetries were found: task selection, commitment, cost currency, the
wait action, contention visibility, and constraints-in-code-vs-text. The
last is deliberate and is the research question. The fixes are b1g,
noop-off, vlm1-blind, and holding cost currency fixed within any compared
pair.

Deferred with a stated rule: **b1-timed** (tick-ranked tiebreak) only fires
when a task has more than one legal arm, so it is gated on a diagnostic
measuring the fraction of decisions with more than one legal arm. Note that
the v5 class-based framing raises that fraction by design, so the diagnostic
must be re-run on the new layouts.

Cut as a column: the **order-permutation sweep**, which becomes a one-off
diagnostic reported in limitations.

### 5.7 Pad-choice asymmetry (found 07-31, unresolved)

The VLM's output schema includes an optional pad; every classical column
delegates pad choice to the router. This is an unlisted axis. Recommended
first step is measure-only: log VLM-proposed pad against router pad on every
relay decision and report the agreement rate. Giving b2 min-over-pads is
exactly optimal only if no round assigns two relay tasks simultaneously,
because pads are exclusive; otherwise it becomes a 3-index assignment
problem, which is NP-hard and would kill b2's optimality claim. **Gate:
count multi-relay rounds in existing logs before deciding.** Never give pad
choice to b1: it is shared code and would invalidate everything, timing
calibration included.

### 5.8 Dependencies and task type, both examined and kept out of scope

Relays are intra-task precedence handled by the Coordinator via
`waiting_on`, invisible to allocators. Inter-task chains are unsupported,
and the ND method-class label is the deliberate reason; adding them would
collapse Objection A, the exclusion of time-extended baselines. Write one
paragraph in the taxonomy section distinguishing intra-task from inter-task
precedence and excluding the latter with grounds.

On task type: avoid co-manipulation (changes the Korsah class to MR), and
avoid tool-use, kitting and assembly (inter-task precedence). New primitives
would invalidate the timing fit. The adopted direction is to **tighten
heterogeneity through layout, not task type**.

---

## 6. Backlog, in priority order

**Priority 1, gates other work**

1. Defuse the `--allocator b2` CLI trap (Section 3.4 item 1). Nothing should
   run in matrix mode until this is done.
2. Add a **cheapest-arm concentration metric** to `layout_audit.py`. It
   would have caught L7 before nine episodes were spent. This is the
   immediately-next build the user was asked about.
3. Get the four v5 clarifications answered, revise, and save as
   `claude/scope-v5-<date>.md`.

**Priority 2, cheap and unblocking**

4. Build **b1g** (greedy-global), the VLM's class-matched peer. About 20
   lines reusing the random allocator's shuffle-then-walk skeleton with a
   cheapest-first pick.
5. Build **vlm1-blind** (remove `zone_locks`, `zone_inbound` and G2 from the
   state).
6. Add `contended_at_claim` to the task record so the contention coefficient
   lambda is measured rather than chosen.
7. Fix the `eligible_arms` R3 relay wording contradiction.
8. Run the two one-hour log analyses that gate design decisions: the
   multi-relay-round count (pad question) and the more-than-one-legal-arm
   fraction (b1-timed question).

**Priority 3, needed for the matrix**

9. Build `analysis/lower_bound.py` as a proper module. The prototype gave
   1322 ticks on L6.
10. `noop-off` and `repair` (Accepted@k) prompt variants.
11. Trap detector and probe-set harvester (the E2 gate).
12. Submission-order shuffle flag for b1, as the one-off ordering diagnostic.
13. Tier 0 layout, computed chance-legality, spec-table regeneration script.

**Priority 4, optional**

14. `vlm-batch`, which decides all assignments in one round (2 to 3 days).
15. CP-SAT oracle.

**Administrative**

16. Send scope revision 4 (or 5) to Dr. Zhang, with the basket reachability
    question as a separate ask.

---

## 7. Mistakes made in past sessions, so they are not repeated

- Bundling many file changes into one delivery. The user explicitly asked
  for step-by-step builds on the previous version.
- Overstating evidence (the "21 of 21 rejections" claim) when the auditing
  tool did not know about the field in question.
- Writing duplicate object physics facts from memory instead of copying
  them. Caught only by an explicit field-equality check.
- Two failed patch scripts against `ycb_objects.py` with bad brace indices,
  producing syntax errors; recovery was to restore the clean file from the
  zip and use a precise single edit.
- Delivering `layouts.py` and then running episodes before it was installed,
  producing `cannot import name 'LAYOUTS'`.
- Arithmetic errors inside harness expectations (not the code under test).
- A harness anchor bug: `txt.index("R5")` matched inside R3's body text.
- Building L7 against the wrong objective, which cost nine episodes.

---

## 8. How to resume

First, confirm the user has installed `fourarm_v20260731a.zip` (Section 3.0)
and that the Isaac regression gate passed against it. Everything in the
backlog assumes that tree.

Then ask the user which of Priority 1 to start. The default recommendation is the
cheapest-arm concentration metric in `layout_audit.py`, because it is small,
it is the direct consequence of the most recent finding, and it protects
every future layout build. Propose the approach, get approval, then deliver
the single file with its path and md5.
