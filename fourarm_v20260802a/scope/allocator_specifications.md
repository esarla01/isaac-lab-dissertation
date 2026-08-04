# Allocator specifications and characterisation

Reference for the dissertation's Allocator Designs section. Written 2026-07-29
against the implemented code. Status is marked per allocator.

Every allocator is a callable with one signature, so the Coordinator beneath
them is identical for every column and cannot contribute to differences:

    allocate(task, obj_xy, idle_arms, zonemap, disabled=()) ->
        (arm_name | None, target_xy | None, subtask | None)

A returned subtask is a relay's first leg (carry to an exchange pad). Feasibility
is enforced below every allocator by the validator; efficiency is measured and
never vetoed.

---

## 1. Characterisation matrix

| Column | Information | Commitment | Cost function | Constraints as | Wait action | Horizon | Taxonomy |
|---|---|---|---|---|---|---|---|
| random-valid | global | greedy matching | none | code | no | now | ND [ST-SR-IA] iterated |
| b1 | local (one task) | one assignment | distance to object | code | no | now | ND [ST-SR-IA] iterated |
| b1g | global | greedy, cheapest-first | leg_cost or metres | code | no | now | ND [ST-SR-IA] iterated |
| b2 | global | joint matching | leg_cost or metres | code | no | now | ND [ST-SR-IA] iterated |
| b2 + contention | global | joint matching | + zone surcharge | code | no | now | ND [ST-SR-IA] iterated |
| vlm1 Text | global (text) | one assignment | implicit | **text** | **yes** | now | ND [ST-SR-IA] iterated |
| vlm2 Text+Image | global (text + frame) | one assignment | implicit | text | yes | now | ND [ST-SR-IA] iterated |
| vlm1 + eligible_arms | global, capability resolved | one assignment | implicit | text (list) | yes | now | ND [ST-SR-IA] iterated |
| vlm1-blind | global minus lock state | one assignment | implicit | text | yes | now | ND [ST-SR-IA] iterated |
| vlm1 noop-off | global (text) | one assignment | implicit | text | **no** | now | ND [ST-SR-IA] iterated |
| vlm1 + repair | global (text) | one assignment, k=3 | implicit | text + cause | yes | now | ND [ST-SR-IA] iterated |
| vlm-batch | global (text) | **joint** | implicit | text | yes | now | ND [ST-SR-IA] iterated |

Anchors are not allocators and appear in Section 4.

Two structural notes. The horizon column is uniform: no allocator plans future
assignments, which is the one dimension deliberately held constant. The
constraints column is where the research question lives: classical columns
receive constraints as executable code, the VLM receives them as prose.

---

## 2. Classical allocators

### 2.1 random-valid  (status: built, harness passing)

**Approach.** On each state change, shuffle the ready tasks, walk them in that
random order, and give each a uniformly random arm from those that could legally
take it, while unassigned idle arms remain. Answer the Coordinator's per-task
calls from that plan; decline tasks the shuffle did not select.

**Feasibility.** Not reimplemented. Each candidate arm is tested by calling the
real `rule_based_allocate` with a single-arm list, so "legal" is byte-identical
to b1 and b2, including relay routing, the strict-progress pad rule, and the
capability checks.

**Determinism.** The plan's RNG is seeded on (episode seed, sorted idle arms,
sorted ready task ids), so an identical state yields an identical plan
regardless of call order, and episodes reproduce to the tick.

**Role.** The performance floor. Kills the objection "any legal assignment would
score about the same".

**Design history worth recording.** The first version randomised only the arm
for whatever task the Coordinator offered next. Measured on the designed layout
every such decision had exactly one legal arm, so the floor reproduced b1 tick
for tick: the freedom it randomised was empty. The allocation decision that
matters is *which task* gets the arm, which is why the shuffle is over tasks.

**Limitation, stated rather than hidden.** This is a random *greedy* matching,
not a uniform sample over maximal matchings; uniform sampling over matchings is
a harder problem and is not claimed. Greedy is the right choice anyway, because
it matches b1's protocol, so the floor differs from b1 in knowledge only.

### 2.2 b1, rule-based  (status: exists)

**Approach.** The Coordinator offers actionable tasks in submission order. For
the offered task: filter to idle arms that can grasp the object; keep those that
reach both the object and its destination; assign the one whose base is nearest
the **object**. If no single arm qualifies, route via the exchange pad nearest
the destination that makes strict progress toward it, provided some feasible
first arm and some capable finisher exist.

**Characterisation.** Local information (it never sees the queue), sequential
commitment, work-conserving, distance-ranked.

**Role.** The canonical naive rule: what a competent engineer writes without a
calibration campaign. It is the practical bar the model must clear.

**Documented weaknesses, which are the point rather than defects.** No queue
view, so performance depends on offer order (Gerkey and Mataric 2002 identify
this as the characteristic weakness of greedy allocation). It can spend a
specialist arm on shared work. And its ranking uses base-to-object distance
only, ignoring where the object is going, which on L6 makes it prefer a
mid-table Franka (0.81 m to the object) over a UR (1.27 m) for a task the Franka
then takes 2.1x longer to finish.

**Guarantee.** Work-conserving list scheduling is within a factor of two of
optimal makespan (Graham 1966); the family is 3-competitive online.

**Planned variants.** `b1-timed`, ranking by `leg_cost` over the full route
instead of base-to-object distance, isolating the distance-metric artefact from
greed itself. And a permuted-submission-order run whose makespan variance
measures the cost of the ordering constraint directly.

### 2.3 b1g, greedy-global  (status: TO BUILD, ~20 lines)

**Approach.** On each state change, enumerate every feasible (ready task, idle
arm) pair with its cost. Repeatedly take the cheapest remaining pair, commit it,
remove that arm and task from consideration, and repeat while feasible pairs
remain. Answer per-task calls from the plan.

**Why it exists.** The VLM's structural profile is global information with
sequential commitment. Neither b1 (local, sequential) nor b2 (global, joint)
shares it, so before b1g the VLM had **no class-matched peer**. b1g is that
peer: same information, same commitment, same horizon, and the only difference
is that a cost function decides instead of a model.

**What it decomposes.** b1 to b1g measures the cost of local information and
fixed ordering. b1g to b2 measures the cost of sequential commitment. No prior
work in the LLM allocation literature separates these.

**Implementation note.** The random allocator's shuffle-then-walk skeleton
already performs exactly this sequencing; replacing the random pick with a
cheapest pick gives b1g, reusing the same feasibility delegation, plan cache and
`invalidate()`.

### 2.4 b2, optimisation-based  (status: exists, with switches)

**Approach.** On each state change (signature = idle arm set plus ready task
set), build a cost matrix over idle arms by ready tasks. Feasibility per pair is
delegated to the real `rule_based_allocate` with a single-arm list, so
direct-versus-relay semantics are byte-identical to b1. Solve for the matching
that first maximises the number of real assignments and then optimises the
objective. Answer per-task calls from the matching; fold identical consecutive
replans into one log entry with a repeat counter.

**Objectives.** `minisum` minimises total matching cost, solved by the Hungarian
method (scipy) on a sentinel-padded matrix and cross-checked against exhaustive
enumeration every replan. `minimax` minimises the worst single pair cost, which
is the bottleneck assignment problem and needs its own criterion rather than
transformed Hungarian costs; at four arms the exhaustive enumeration is exact,
so it is authoritative there.

**Cost currency.** `distance` prices one-way metres (base to object to
destination) and is byte-identical to every episode recorded before 2026-07-29.
`estimate` prices the full round trip in ticks via `leg_cost(arm, route_m(...))`,
where `route_m` runs base to object to destination to **home**, matching the span
the timing coefficients were fitted over. Relay legs are priced as two round
trips, the second at the cheapest capable finisher, whose fixed per-task cost
subsumes the distance-mode handover surcharge.

**Measured effect of the currency, on L6 seed 0:** makespan 3125 to 2615,
travel 45.17 m to 42.96 m, idle fraction 0.481 to 0.381. It improved on all
three, and it moved b2 from worst of four columns to second.

**Contention variant.** An optional surcharge on any pairing whose required
zones are currently held or reserved by another arm; 0.0 by default, which is
the pre-registered contention-blind classical baseline. The coefficient is to be
**measured, not chosen**: the mean additional blocked ticks incurred by tasks
claimed into a contended zone versus a free one, computed from the per-task
`blocked_ticks` instrumentation, with a sensitivity sweep reported alongside.

**Role.** The optimisation reference. Kills "no classical optimiser was tried".

**What b2 is NOT.** It is not a makespan ceiling and must never be described as
one. It is provably optimal for *its cost function*, on *this round*. Per-round
optimality does not compose over a horizon: b2's per-round thrift produced more
idleness than b1 and finished 643 ticks later on the designed layout, and 3125
against b1's 2481 on L6. It also cannot choose to wait for a busy arm.

---

## 3. Model-based allocators

All VLM columns share the guarded protocol: build the structured state, render
the prompt, parse the JSON reply, validate, allow one corrective retry, then
fall back to the rule floor. Inference happens in frozen simulation time, so all
in-sim metrics are latency-independent. Every consult is logged with its exact
prompt and, in the image condition, the exact frame bytes.

### 3.1 vlm1, Text  (status: exists)

**State.** Arms with type, grasp and payload limits, delicate capability,
current state, held object and end-effector position. Objects with position,
zone, pad occupancy, `grasp_m`, `mass_kg`, `delicate`, and `reach_ok_arms`.
Tasks with id, object, destination and status. Baskets and exchange pads with
position, zone and `reach_ok_arms`. Zone locks, inbound zone reservations, the
last six events, and blocked-tick metrics.

**Prompt.** Sectioned: HARD RULES R1 to R7, which the validator enforces, and
GUIDANCE G1 to G5, which it never vetoes. The split mirrors the architecture, so
the model is told which instructions can get a proposal refused and which only
make it better.

**Output.** One task, one arm, an optional pad, an optional basket, the zones
occupied, and a one-sentence reason. Or a deliberate wait.

**Characterisation.** Global information as text, sequential commitment with
full replanning, no explicit cost function, constraints as prose, and the only
column with a wait action.

**Role.** The treatment.

### 3.2 vlm2, Text+Image  (status: exists)

Identical to vlm1 with one addition: the overhead camera frame, rotated so its
top edge is north and right edge east, matching the text state's convention. The
user text is byte-identical to vlm1's by construction, so the image block is the
single added variable.

**Role.** The vision contrast. Kills "the image was doing the work".

### 3.3 vlm1 + eligible_arms  (status: exists)

Each task additionally carries `eligible_arms`: the arms capable of the object
that also reach both the object and its destination, with disabled arms removed.
R3 changes from "perform these three comparisons" to "use this authoritative
list", and an empty list is stated to mean a relay is required.

**Role.** The single most important ablation, because it separates the two
competences the research question asks about. Constraint lookup is removed
entirely, so any allocation failure that survives is pure judgement.

**Known defect to fix before use.** On relay-requiring tasks the list is empty,
so R3 as currently worded forbids every arm while R5 demands a pad leg without
naming a capable arm for it. The wording needs a relay clause.

**Preliminary result.** On layout L1, capability rejections fell from 9, 6, 7 to
3 while makespan was unchanged at 2637 ticks.

### 3.4 vlm1-blind  (status: TO BUILD, small)

`zone_locks`, `zone_inbound` and guidance G2 removed from the state and prompt.

**Why.** Contention visibility is currently asymmetric *toward* the VLM: it sees
the lock state and is told to avoid contention, while the classical columns are
blind by design. The b2 contention variant bounds what that visibility is worth
to a cost function; only this ablation measures what it is worth to the model,
which is the quantity of interest. It also class-matches the VLM to the blind
classical columns.

### 3.5 vlm1 noop-off  (status: TO BUILD, prompt-level)

Work-conserving: assign if any legal assignment exists, wait only when none
does. Implemented by forbidding the discretionary wait in the prompt and
treating a wait with legal work available as an invalid proposal, which runs
through the existing feedback-then-fallback path.

**Why.** The noop is the one action the classical columns lack. A 46 percent
observed noop rate means roughly half of all VLM decisions are of a kind no
baseline can make. noop-on stays primary because it is deployment-faithful;
noop-off is the condition quoted whenever a fairness objection is raised.

### 3.6 vlm1 + repair, k=3  (status: TO BUILD, small)

On rejection the validator returns the binding cause and the model is given up
to three attempts. Reports Accepted@1, @2, @3 and the resulting makespan.

**Why.** Comparable systems all provide a correction loop (LTAA has three retry
tiers, SPCA allows eight plan repairs and reports repair roughly doubling
success). Without this, a persistent violation rate can be dismissed as an
artefact of denying the model feedback. Preliminary signal: in one episode,
21 rejections produced zero recoveries after feedback.

### 3.7 vlm-batch  (status: OPTIONAL, 2-3 days)

Emits all assignments for the round in a single inference. Each assignment is
validated individually; illegal ones are recorded as proposal-layer failures and
the legal ones execute, which fits the two-layer architecture without an
all-or-nothing repair policy.

**Why it now has a purpose.** With b1g in the set it completes a factorial:

```
              sequential    joint
cost-based    b1g           b2
model         vlm1          vlm-batch
```

That measures what joint commitment is worth to a cost function versus to a
model. If the model gains less, that is a finding about whether it can exploit
joint structure at all.

**Residual confound, stated.** A batch output is a harder format task, so a
batch loss could be format difficulty rather than commitment structure. The
burden is small here (at most four assignments per round), which is why the
condition is defensible in this cell but was rejected for whole-episode use.

---

## 4. Anchors (not allocators)

### 4.1 Enumeration lower bound  (status: prototyped)

For each object, list the arms that can complete it (capable, reaching the
object, reaching its basket) with the tick cost for each. Objects with one
option are fixed. On L6 only four objects have a choice and each has two, giving
sixteen combinations; enumerate all, sum each arm's total load per combination,
take the busiest arm, and keep the smallest such maximum. Finally take the max
of that and the longest single task.

**Validity.** It ignores zone locks, the fold between tasks, and ordering
constraints. Every omission can only make a real schedule longer, so the result
is a true lower bound.

**Measured on L6:** 1322 ticks, against b1 2481 (1.88x), b2-estimate 2615
(1.98x), random 2850 (2.16x), b2-distance 3125 (2.36x).

**Role.** Replaces b2 as the upper anchor, and quantifies the cost of the
instantaneous-assignment class without introducing a competitor that would
confound the comparison.

### 4.2 CP-SAT clairvoyant oracle  (status: stretch)

Optional interval variables per (task, arm) pair, exactly one selected per task,
no-overlap per arm, no-overlap per zone (the cross-schedule constraint the
problem actually has), precedence edges for relay legs, minimising the maximum
end time. Durations from the timing model.

**Role.** Separates the cost of myopia from the cost of zone exclusion, which
the enumeration bound cannot do.

---

## 5. Excluded, with grounds

**Planning / time-extended allocators.** The treatment is structurally
instantaneous, with no duration representation and no memory between decisions.
Controls must match the treatment, not the problem; a time-extended baseline
would win for reasons unrelated to capability reasoning. The cost of the class
is measured against the anchors instead.

**Repeated auction (b3).** Answered a disruption-regime question no longer in
scope. Costed at three to five days in the baseline adequacy review.

**CBBA.** With four fully connected arms under a centralised state builder the
consensus phase is a no-op and it reduces to greedy bundle construction, which
b1g now covers. Choi et al. (2009) do not model capability heterogeneity in the
base algorithm.

**Learning-based allocators.** Change the question from pretrained to trained,
and the cost is quantifiable: TwinVLA's deliberately cheap two-arm
capability-homogeneous composition required 25 H100 GPU-days.

**Whole-episode batch VLM.** Confounds commitment structure with output-format
difficulty across rounds, and forces a repair policy that degenerates toward
sequential. Retained only per-round and in the boundary cell.

---

## 6. Build order

1. `b1g` — unlocks the class-matched comparison and two rows of the symmetry table.
2. `vlm1-blind` — cheap, and the higher-value half of the contention pair.
3. `contended_at_claim` on the task record — so the contention coefficient is measured, not chosen.
4. Submission-order shuffle for b1 — quantifies the ordering constraint.
5. Enumeration bound as a proper module.
6. `noop-off` and `repair` prompt variants.
7. `vlm-batch`, only if the schedule holds.
