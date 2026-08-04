# Constraint Knowledge or Allocation Judgement? A Guarded, Decision-Level Evaluation of Vision-Language Task Allocation in a Heterogeneous Four-Arm Cell

MSc Robotics dissertation scope, revision 4 (2026-07-29).
Supersedes revisions 2 and 3; synthesises both following supervisor guidance. A short change log is given in the Appendix.

**The document in one sentence.** This dissertation investigates whether the primary limitation of vision-language models in heterogeneous robotic task allocation is understanding capability constraints or making good allocation decisions; it introduces a guarded evaluation framework that separates these two capabilities and compares a VLM allocator with classical task-allocation methods under increasing capability scarcity.

Every section below serves that sentence.

---

## 1. Problem and motivation

Flexible manufacturing and laboratory cells increasingly combine robot arms of different types, because no single arm offers long reach, fine manipulation and delicate handling at once. Such a cell must continuously decide which arm performs which task, online, under capability, reachability, handover and shared-workspace constraints.

Vision-language models are increasingly proposed as the decision-maker for this problem, but existing evaluations conflate two different questions: whether the model understands which assignments are physically possible, and whether it chooses well among the possible ones. Three specific gaps motivate this work, based on our audit of sixteen LLM/VLM multi-robot papers and a re-check of the literature as of July 2026:

1. **No evaluation reports the semantic capability-violation rate**: proposals that are well-formed and parseable but assign a task to a physically incapable arm. The closest work (SPCA, 2026) reports pre-verification validity over PDDL well-formedness, not over physical capability. Li et al. (2025) state that no existing benchmark reports constraint-violation rate as a primary metric.
2. **To our knowledge, no published work benchmarks an LLM or VLM allocator against assignment-problem optimisation (Hungarian or bottleneck matching) in a manipulation domain.** Only two of the sixteen audited papers use any classical comparator at all.
3. **No audited paper states which class of allocation problem it solves**, so results cannot be compared to each other or to three decades of classical MRTA work.

A fourth observation motivates the domain. The strongest recent multi-arm systems achieve their scale by assuming capability homogeneity: RoboBallet coordinates eight identical Frankas where any robot can perform any task, and TwinVLA composes two structurally symmetric arms with no role assignment at all. The leading multi-arm systems therefore operate in cells where this dissertation's research question cannot even be posed. This work operates in the heterogeneous regime they exclude.

## 2. Research question

**RQ. When a vision-language model is used as the task allocator for a heterogeneous multi-arm cell, is its binding limitation constraint knowledge (knowing which arms may do a task) or allocation judgement (choosing well among legal options), and how does each change as capability constraints tighten?**

The two competences, defined:

- **Constraint knowledge** is a lookup: the bowl is delicate, so only a Franka may take it. The system's validator performs this check in three lines of code. It is the floor of the measurement, not the subject.
- **Allocation judgement** is opportunity-cost reasoning over scarcity: if ur_e is the only arm that can complete the large clamp, spending ur_e on a soup can that three other arms could take strands the clamp. This cannot be reduced to a lookup, greedy methods fail it by construction, and no published evaluation measures whether a VLM has it.

End-to-end success metrics conflate the two. Separating them is what this dissertation is for.

## 3. Contributions

1. **A guarded three-layer evaluation protocol** that separates what the model proposes (pre-validator), what the system decides (post-validator), and what the cell executes, so that constraint knowledge and allocation judgement are measured independently rather than inferred from task success.
2. **A decision-level benchmark for allocation judgement under capability scarcity**: approximately 100 frozen decision states, identical across all allocators, with a chance-legality reference, scored by trap resolution, one-step regret and outcome-conditioned agreement.
3. **An empirical characterisation of a VLM allocator against classical assignment methods** spanning a random-legal floor, a greedy heuristic, joint cost-minimising matching, and a clairvoyant anchor, across three levels of capability scarcity, with paired seeds and confidence intervals throughout.
4. **Open artefacts**: the episode schema, the frozen probe set, the layout suite and the verification harnesses, none of which exists in the audited literature.

## 4. Taxonomy and assumptions

### 4.1 An ND method class on an XD problem, by design

Under Gerkey and Mataric (2004) and Korsah et al. (2013), the **problem** is XD [ST-SR-TA]: single-task arms, single-robot tasks, a time-extended horizon, with cross-schedule dependencies (zone mutual exclusion, relay precedence). All evaluated **methods**, including the VLM, are ND [ST-SR-IA] applied online: instantaneous assignment, re-invoked on every state change.

This mismatch is deliberate and defensible on four grounds. First, controls must match the treatment, not the problem: the VLM is structurally an instantaneous method (one state in, one assignment out, no memory, no durations), so a time-extended baseline would win for reasons unrelated to the reasoning under study. Second, the restriction is bounded: work-conserving dispatch is within a factor of two of optimal makespan (Graham 1966). Third, the cost of the class is measured, not ignored: makespan is reported as a gap above the anchors of Section 7.3. Fourth, the same is silently true of every LLM allocator in the audited literature; this document states the class where they do not.

### 4.2 What each allocator knows

Fairness means equal information at the points that matter, disclosed asymmetry elsewhere. The information matrix is explicit:

| Information | random | b1 | b2 | b2 lock-aware | vlm |
|---|---|---|---|---|---|
| Task specs and arm capabilities | code | code | code | code | text |
| Object and destination positions | yes | yes | yes | yes | yes (text) |
| Reachability | raster | raster | raster | raster | listed per point (same raster) |
| Current zone locks and inbound | no | no | no | yes (cost term) | yes (text, G2) |
| Future lock timeline / durations | no | no | no | no | no |
| Execution history | no | no | no | no | last 6 events |
| Overhead image | no | no | no | no | vlm2 only |

Three asymmetries exist and each is justified rather than hidden. The VLM sees current locks because the text state is its only interface to the cell and omitting locks would manufacture a handicap no deployed system would impose; the classical baselines are lock-blind because that is what the textbook methods are; and the **lock-aware b2 control quantifies exactly what this asymmetry is worth**, so any VLM advantage cannot be attributed to lock visibility without meeting that control first. The future lock timeline is unknown to everyone, which is symmetric, and is precisely the cost of running instantaneous methods on a time-extended problem, absorbed into the anchor gap. Constraints reach the classical allocators as code and the VLM as text; that difference is not a confound but the subject of the thesis (Section 9, objection B).

### 4.3 Standing assumptions

Freeze-time inference: the simulation pauses during model calls, so all in-sim metrics are latency-independent. Guard principle: feasibility and safety are enforced below the allocator; efficiency is measured, never vetoed. Execution uses ground-truth positions in all conditions. Inter-arm safety is discrete zone mutual exclusion at the resource layer: this gives every column an identical, reproducible substrate (a precondition for paired seeds), it matches how commercial cells are certified, and its serialisation cost is measured (M8 blocked ticks) rather than assumed negligible.

## 5. Architecture: three layers

The system separates three layers, and the evaluation measures each:

1. **Proposal layer.** What the allocator asks for. For the VLM this is the raw model output, logged before validation. For classical allocators the proposal is legal by construction, so this layer characterises the model alone, against a chance-legality reference rather than a rival.
2. **Decision layer.** What the system commits to: the validator accepts, rejects with a cause, or (for the VLM) permits one repair attempt before falling back to the rule. The committed allocation, on identical frozen states, is where allocation judgement is measured.
3. **Execution layer.** What the cell achieves: the coordinator, zone locks and arms turn decisions into outcomes. Feasibility is equalised here for every column by the guard, so execution metrics compare allocation quality on equal terms.

The allocator is responsible for its decisions; the guard, locks and coordination influence execution identically for every column. Allocation quality and execution quality are therefore reported separately and never conflated.

## 6. Experimental design

### 6.1 The manipulated variable is constraint pressure

Two factors: constraint pressure (three tiers) by allocator. Tiering by difficulty is standard in the comparison literature (SMART-LLM, COHERENT, DEXTER-LLM, LaMMA-P).

- **Tier 0, unconstrained.** Only objects every arm can handle. Capability reasoning is unnecessary by construction; chance legality is 1.00 by design. The zero point of the dose-response.
- **Tier 1, moderate.** The designed layout L1 (frozen, validated): mixed shared and specialist tasks.
- **Tier 2, scarce.** The capability-trap and relay-heavy layouts L4 and L3 (frozen, validated), with traps as the counted unit of difficulty. Required relays are folded in here as the limiting case of scarcity.

**Tier validity is demonstrated, not assumed**, by three published quantities per tier: chance-level legality (fraction of uniformly random arm-task pairs that are legal), the count of single-capable tasks, and the measured floor-to-reference dynamic range (E0/E1). If these do not order the tiers as intended, the tiers are redesigned before the main run.

### 6.2 Allocator columns

**Four primary columns**, the main comparison every figure leads with:

| Column | Role |
|---|---|
| random-valid | zero-knowledge floor among legal moves |
| b1 rule-based | greedy heuristic reference (the cost of greed) |
| b2 joint matching | optimisation-based assignment baseline, optimal for its per-round cost function, not for episode makespan (the cost of myopia) |
| vlm1 (Text) | the treatment, deployment-faithful (noop on) |

b2 is run under both MiniSum and MiniMax (bottleneck) objectives; the stronger per tier is the headline classical column and the other is an appendix entry. b2 is never described as an optimal ceiling: per-round optimality does not compose over a horizon, and shakeout data showed b1 beating b2 by 643 ticks.

**Secondary conditions**, each answering exactly one objection, reported in the ablation subsections rather than the main figures: vlm2 (Text+Image; vision), vlm1 noop-off (class-matched fairness control), vlm1 + eligible_arms (lookup-free treatment), vlm1 + repair k=3 (the feedback loop objection), lock-aware b2 (the lock-visibility objection), batch-VLM (boundary cell only; the sequential-commitment objection).

**Anchors**, computed rather than run as competitors: the analytical lower bound (defined as the maximum of the per-arm workload, relay critical-path and travel bounds; tightness validated on the boundary cell and three frozen Tier 2 instances) and a CP-SAT clairvoyant solve on those same frozen instances, reported as best-known if optimality is not proven within the time limit.

### 6.3 Four core experiments

| ID | Content | Cost | Priority |
|---|---|---|---|
| **E0** | Pilot gate: random-valid, b1 and b2 on Tier 2, 5 reps. Tests the dynamic-range gate before any API spend. | ~15 GPU | Must |
| **E1** | Episode comparison: all tiers, four primary columns (plus noop-off on Tiers 1-2), paired seeds, classical at 10 reps, VLM at 5. Carries the execution-layer claims. | ~130 GPU, ~25 API | Must |
| **E2** | Decision-level evaluation on the frozen probe set: all classical columns plus four VLM conditions (Text, Text+Image, eligible_arms, noop-off), ~100 states, 3 queries each. Includes the repair curve (Accepted@k, k up to 3, on Tier 2 rejections). Carries the constraint-knowledge and judgement claims. | ~600 calls + ~10 API | Must |
| **E3** | Generalisation checks: a cross-family backbone on Tier 2 (5 reps; minimum size justified against SPCA's sub-8B floor effect), and the boundary cell (10 seeds, all columns plus batch-VLM, exact regret over the 24 enumerable matchings). | ~15 API | Should |

Cut line if time compresses, in order: boundary cell, backbone, reduce the probe set from 100 to 60 states. E2's probe set and repair curve are never cut; they carry the thesis.

### 6.4 The decision probe set (the core of E2)

Episode-level comparison of judgement has a hidden flaw: each allocator's earlier choices change the state, so different allocators meet different decision situations, and comparing their rates compares different test sets. The probe set fixes this by freezing approximately 100 decision moments, harvested from real runs across all tiers and source columns (including a vlm1-sourced stratum so the set is not off-distribution for the treatment), filtered by the trap detector, stratified roughly two trap states to one control state, and versioned. Every allocator answers the identical question on the identical state. One episode yields many decisions, so this also raises the sample for the central hypothesis from 5 episodes to about 100 decisions per condition. Its limitation is stated in advance: a decision is not an episode, so outcome-level claims stay with E1.

**Trap definition.** A decision point where (a) exactly one idle-or-soon-idle arm can complete some queued task, (b) that arm is locally attractive (nearest capable) for a different, shared task, and (c) at least one other arm can take the shared task. Preserving the scarce arm is correct; spending it is legal but wrong. Trap resolution is one of three decision-quality metrics, alongside one-step regret and outcome-conditioned agreement, so the judgement claim does not rest on a single construct.

## 7. Evaluation: three metric layers

### 7.1 Constraint knowledge (proposal layer; characterises the model alone)

- **Chance-level legality per tier**, the reference for every figure in this layer; without it a validity number is not interpretable across tiers.
- Accepted@1, and the Accepted@k repair curve (k = 1, 2, 3) on Tier 2.
- Rejections by cause, with capability split by binding limit (grasp, payload, delicate).
- Missed relay necessity.
- Self-consistency: modal agreement across three queries on identical states, separating sampling noise from reasoning.

### 7.2 Allocation judgement (decision layer; probe set)

- Trap resolution rate on identical frozen states, per tier and column.
- One-step regret in ticks, where the timing model permits enumeration.
- Decision agreement with b1 and b2, conditioned on outcome (a bare agreement rate is ambiguous; agreement split by whether the disagreeing choices did better is informative).
- Text versus Text+Image paired within-state agreement (vision claim).

### 7.3 Execution performance (episode layer; feasibility equalised by the guard)

- Completion; makespan, also as a gap above the analytical lower bound and, where available, the CP-SAT anchor; travel distance; idle fraction.
- Blocked ticks as its own column: the measured cost of the zone-lock substrate.
- Diagnostics (reported, not headline): pad wait, noop rate by round, per-arm utilisation.

## 8. Hypotheses

Pre-registered, falsifiable, one primary endpoint each. None predicts a winner; each predicts an observable behavioural difference, and the dissertation is valid whichever allocator performs best.

- **H1a (gate; endpoint: Tier 2 floor-to-reference spread, E0).** The dynamic range on Tier 2 exceeds measured noise. If not, tiers are redesigned before the main run.
- **H1b (endpoint: spread by tier, E1).** Dynamic range varies with constraint pressure. Monotonic widening is not assumed: near-forced assignments at extreme scarcity may collapse the range, and a peak at intermediate pressure is a reportable outcome, not a failure.
- **H2 (endpoint: capability-violation rate versus chance legality, by tier).** The VLM's proposals are legal at a rate above chance but below one; the violation rate tracks constraint density relative to the chance reference; and it remains nonzero both when the feasible arm set is supplied and labelled authoritative, and when the validator returns the binding cause with up to three repair attempts. (Preliminary evidence exists for the first clause; the repair clause is a genuine open test, and if violations collapse to zero under repair, H2 is revised and that finding is reported.)
- **H3 (endpoint: paired difference in violations versus paired difference in makespan, E2/E1).** Interventions move the layers independently: supplying eligibility substantially reduces proposal-layer violations without a proportional change in executed makespan. Preliminary: rejections fell 9/6/7 to 3, makespan unchanged at 2637. A rival result is engaged: LaMMA-P finds capability specification produces its largest success gain, but there the specification also constrains the planner's search space, whereas here it reaches only the proposal step and the guard already equalises feasibility downstream.
- **H4 (endpoint: trap resolution on the probe set).** Decision-level metrics on identical states resolve differences between allocators that episode-level metrics cannot, and they locate the VLM's decision quality within the floor-to-reference bracket per tier. The tier trend is the diagnostic: a flat VLM-to-b1 gap across tiers indicates a limitation unrelated to capability pressure; a widening gap indicates the judgement the tiers demand is what is missing. Either answers the RQ.
- **H5 (endpoint: paired within-state Text versus Text+Image agreement, TOST).** With a complete structured state, the image channel leaves decisions equivalent within a pre-stated margin, tested for equivalence on ~100 paired decisions, not by failure to reject on five makespans.

## 9. Design rationale: objections and answers

Five objections, each with the design feature that answers it. (Longer treatments of each lived in revisions 2 and 3; this section keeps only what an examiner needs.)

**A. "ND methods on an XD problem is a mismatch."** The treatment is itself ND [ST-SR-IA]; controls match the treatment, not the problem. The restriction carries Graham's factor-of-two bound, its cost is measured against the anchors, and a genuinely time-extended method (RoboBallet is the concrete instance) would win for reasons unrelated to capability reasoning and cannot run on a heterogeneous cell at all.

**B. "Classical methods make no mistakes; the comparison is rigged."** Only for legality mistakes, which they avoid because their constraints are code. Quality mistakes are made by every column, and the guard equalises legality at execution, so the execution layer compares quality alone. The proposal layer is referenced against chance, not against rivals. Constraints-as-code versus constraints-as-text is not a confound; it is the research question. The commitment-structure variant of this objection (sequential versus joint) is answered by the batch-VLM condition in the boundary cell, where the comparison is exact.

**C. "The information available to allocators is not comparable, especially zone locks."** The information matrix (Section 4.2) discloses every asymmetry. The one that favours the VLM (current locks) is bounded by the lock-aware b2 control; the future lock timeline is unknown to all columns symmetrically; and the substrate's serialisation cost is measured as blocked ticks rather than assumed away.

**D. "Probe states are artificial; the VLM would not reach them."** All states are legal and reachable by construction and harvested from real runs; a vlm1-sourced stratum is included and source column is a reported covariate. The alternative, comparing judgement across diverged trajectories, compares different test sets and is strictly worse. Episodes remain in the design for outcome claims.

**E. "Why these allocators and not others?"** Each column is an instrument for one quantity the design requires, and each secondary condition kills one named objection. Exclusions with recorded grounds: repeated auctions answered a disruption question no longer in scope; CBBA degenerates to greedy under a centralised state with four fully connected arms; learning-based allocators change the question from pretrained to trained; full time-extended solvers are represented by the CP-SAT anchor rather than run as competitors.

## 10. Work plan

Statistical machinery carried from revision 3: paired seeds everywhere; asymmetric repetitions (classical 10, VLM 5); GLMM with per-episode random intercepts for clustered counts; cluster bootstrap for probe metrics; ordinal tier trend tests; TOST for equivalence; one declared primary endpoint per hypothesis; confidence intervals on every reported difference.

**Week 1.** Finish E0 gate items: b2 MiniMax objective (random-valid allocator is built and harness-verified; eligible_arms is built), Tier 0 layout, chance-legality computation, analytical lower bound implementation, regenerate both specification tables from cell_config by script, fix the eligible_arms R3 relay wording. Run E0.
**Week 2.** Trap detector; probe-set harvester; freeze the versioned probe set. Repair loop (Accepted@k) and three-query consistency path. Finish eligibility ablation seeds on L1. Timing calibration completes (tool delivered; awaiting episode data).
**Week 3.** Run E2 (probe set and repair curve) early, since it carries the thesis and a surprise needs reaction time. E1 classical columns in parallel (GPU only).
**Week 4.** E1 VLM columns; E3 if on schedule; CP-SAT anchors in the background.
**Week 5 onward.** Analysis and writing. Sections 1 through 5 of this document can be drafted into thesis chapters at any point.

Gating: Week 1 items gate E0; the trap detector gates E2; E2 and E1 gate the results chapter.

---

## Appendix: change log against revisions 2 and 3

From revision 2, kept: the RQ, the two-competence framing, the tier design, the trap construct, paired seeds, the objection format. From revision 3, kept: the decision probe set (now the core of E2 rather than a separate experiment), chance legality, the repair curve, self-consistency, both b2 objectives, the CP-SAT anchor, the narrowed gap claims, the RoboBallet/TwinVLA positioning.

Changed in revision 4, per supervisor guidance: contributions reduced to four; primary columns reduced to four with everything else demoted to named secondary conditions; b2 renamed from "optimal ceiling" to an optimisation-based assignment baseline optimal only for its per-round cost function; allocation quality and execution quality separated architecturally (Section 5) and metrically (Section 7); hypotheses rewritten to predict observable behaviour rather than winners; the information matrix added (Section 4.2); tier validity made demonstrable rather than assumed (Section 6.1); trap resolution demoted from the sole judgement metric to one of three; the lock-aware b2 promoted from conditional to an always-run secondary control (it is GPU-only and cheap, and it closes the contention objection in both directions); objections reduced from nine to five; experiments consolidated from eight IDs to four; the disruption annex remains deleted.
