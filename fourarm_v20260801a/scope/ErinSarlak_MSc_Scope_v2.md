# From Constraint Knowledge to Allocation Judgement: A Guarded Two-Layer Evaluation of Vision-Language Task Allocation in a Heterogeneous Four-Arm Cell

MSc Robotics dissertation scope, revision 2 (2026-07-28).
Supersedes "From Rules to Reasoning" (revision 1). Changes from revision 1 are structural and are catalogued in Section 10.

---

## 1. Problem and gap

Flexible manufacturing cells increasingly combine robot arms of different types, because no single arm offers long reach, fine manipulation and delicate handling at once. Such a cell must continuously decide which arm performs which task, online, under capability, reachability, handover and shared-workspace constraints.

Vision-language models are increasingly proposed as the decision-maker for this problem. The existing evaluations share three weaknesses, documented in our literature audit of sixteen LLM/VLM multi-robot papers (baseline adequacy review, 2026-07-28):

1. They report only end-task success. None reports what the model asked for before a safety layer corrected it. The central survey of the field (Li et al. 2025) states this directly: none of the existing benchmarks reports hallucination or constraint-violation rate as a primary metric.
2. They use almost no classical baselines. Only two of sixteen papers compare against any classical optimisation method. No published work benchmarks a VLM allocator against the Hungarian method, auctions or CBBA in a manipulation domain.
3. They do not state which class of allocation problem they solve, so results cannot be compared to each other or to three decades of classical MRTA work.

This dissertation fills all three: a guarded architecture that separates the model's proposals from the cell's executions, a baseline set spanning a random floor to a provable per-round optimum, and an explicit taxonomy placement.

## 2. Taxonomy placement

Under Gerkey and Mataric (2004) and Korsah et al. (2013), the problem instance is **XD [ST-SR-TA]**: single-task arms, single-robot tasks, a time-extended horizon, with cross-schedule dependencies (zone mutual exclusion, relay precedence) and a limited complex-dependency element (the allocator chooses between a direct route and a pad decomposition).

All evaluated allocators, including the VLM, are **ND [ST-SR-IA] methods applied online**: instantaneous assignment, re-invoked on every state change. This is a deliberate scoping decision, stated rather than hidden:

- The comparison is within-class by construction, so differences between columns are attributable to the decision-maker, not to the protocol.
- The same is silently true of every LLM allocator in the audited literature. We state the class; they do not.
- The cost of the class itself is quantified, not ignored: each allocator's makespan is reported as a gap above an analytical lower bound (Section 7), and the dispatch structure carries a classical guarantee (Section 9, objection F).

## 3. Research question

**RQ. When a vision-language model is used as the task allocator for a heterogeneous multi-arm cell, is its binding limitation constraint knowledge (knowing which arms may do a task) or allocation judgement (choosing well among legal options), and how does each degrade as capability constraints tighten?**

The question deliberately separates two competences that end-to-end success metrics conflate:

- **Constraint knowledge** is a lookup: the bowl is delicate, so only a Franka may take it. The validator performs it in three lines. If this were the whole question the thesis would be shallow; it is instead the floor of the measurement.
- **Allocation judgement** is opportunity-cost reasoning over scarcity: ur_e is the only arm that can complete the large clamp, so spending ur_e on a soup can that three other arms could take strands the clamp. This cannot be reduced to a lookup, greedy methods fail it by construction, and no published evaluation measures whether a VLM has it.

The guarded two-layer architecture is the instrument that separates them: the PROPOSED layer (what the model asked for, pre-validator) measures constraint knowledge; the EXECUTED layer (what the cell achieved, post-guard) measures allocation judgement with feasibility equalised across all columns.

## 4. Hypotheses

Pre-registered, falsifiable, and none assumes the VLM wins. H1 is a manipulation check and gates the rest.

- **H1 (dynamic range).** The spread between the random floor and the optimal ceiling widens as capability pressure increases across tiers. If it does not, the testbed cannot discriminate allocators and this is reported as a property of the cell before any VLM claim is made.
- **H2 (constraint knowledge fails as text).** The VLM violates explicitly stated capability constraints at a persistent, nonzero rate, the rate rises with constraint density, and it does not fall to zero even when the feasible arm set is computed for it and labelled authoritative (the eligible_arms ablation). Classical allocators cannot violate constraints by construction, so this layer characterises the model alone.
- **H3 (dissociation).** Resolving eligibility for the model substantially reduces proposal-layer violations without a corresponding improvement in executed makespan. Preliminary evidence exists: on layout L1, capability rejections fell from 9/6/7 to 3 while makespan was unchanged at 2637 ticks.
- **H4 (scarcity judgement).** In trap situations (Section 6), the VLM's trap resolution rate is compared against b2 (which resolves traps within a round by joint matching) and b1 (which fails them by construction). If the VLM-to-b1 executed gap stays flat as tiers harden, the model's weakness is unrelated to capability pressure; if it widens, the model lacks precisely the judgement the tiers demand. Either outcome answers the RQ.
- **H5 (vision is inert given complete state).** With a complete structured state, the Text+Image condition is indistinguishable from Text-only. This is the honest replacement for the manufactured state-degradation experiment in revision 1.

## 5. Allocators as instruments

No allocator in the set is a contestant. Each returns one quantity the design cannot produce without it, and each kills one rival explanation of the result.

| Column | Class | Quantity it measures | Objection it kills |
|---|---|---|---|
| random-valid | ND [ST-SR-IA] | performance floor per tier | "any legal assignment scores the same" |
| b1 rule-based | ND [ST-SR-IA] | practical heuristic reference | "a hand-written rule does as well" |
| b2 Hungarian (MiniMax) | ND [ST-SR-IA] | per-round ceiling per tier | "the cell is too constrained for any allocator to matter" |
| b2 contention-aware (control) | ND [ST-SR-IA] | isolates value of seeing locks | "the VLM only won because it saw the locks" |
| vlm1 (Text) | ND [ST-SR-IA] | the treatment | |
| vlm2 (Text+Image) | ND [ST-SR-IA] | vision ablation of the treatment | "the image was doing the work" |
| vlm1 + eligible_arms | ND [ST-SR-IA] | lookup-free treatment | "the arithmetic was too hard, not the judgement" |
| vlm1 noop-off | ND [ST-SR-IA] | isolates value of the wait action | "the noop is decorative / stalling" |

Reporting order follows the instrument logic: the floor-to-optimal range is established first (it is the dynamic range of each tier), b1 is placed inside it, and only then is the VLM placed inside it. The results section is thereby an argument, not a leaderboard.

Three structural notes:

- **The anchors are random below and the analytical lower bound above, not b1 and b2.** Per-round optimality does not compose over a horizon: b2's per-round thrift produced more total idleness than b1 (7897 vs 4642 idle ticks) and finished 643 ticks later in shakeout runs, so b2 is NOT a makespan ceiling. b1 and b2 are two classical strategies whose ordering is an empirical finding per tier (b1 = the cost of greed, b2 = the cost of myopia), placed inside the random-to-lower-bound bracket alongside the VLM. b2's per-round optimality is exactly true only in the one-shot boundary cell (Section 6.1) and decays as the horizon lengthens; the design measures that decay rather than assuming optimality holds everywhere.
- **b2 is corrected to optimise the reported metric.** The current implementation minimises total assignment cost (MiniSum) while the headline metric is makespan (MiniMax). A MiniMax objective variant is a small change to the matching, verified against the exhaustive solver in the existing harness.
- **Contention information is disclosed and controlled, not equalised.** The VLM is given `zone_locks` and `zone_inbound` and told (G2) to avoid contention; the classical baselines are contention-blind by design (b2's contention weight is 0, the textbook Hungarian). This asymmetry runs toward the VLM, and the contention-aware b2 control isolates how much seeing locks buys, separately from anything VLM-specific. What NO allocator has is the future lock timeline (durations), which is symmetric, adds noise not bias, and is exactly the IA-on-XD cost measured against the lower bound. Paired seeds convert contention outcomes into signal, since identical layouts mean different blocked ticks are attributable to allocation choices; M8 blocked ticks is therefore reported as its own column, not buried in makespan.
- **The proposal layer has no baseline, by design.** b1, b2 and random cannot propose infeasible assignments; feasibility is what they are made of, not what they are good at. Proposal metrics therefore characterise the VLM alone, the way a datasheet characterises a sensor's error rate. Cross-allocator comparison happens only at the executed layer, where the validator equalises feasibility for every column.

### 5.1 The boundary cell: a class-matched one-shot instance

A degenerate scene of exactly four objects, one per arm's exclusive region, each graspable by every nearby arm, no relays possible, ending after one allocation round. This instance is **ND [ST-SR-IA] exactly**: the method class meets a problem of the same class. Two things become available only here. b2's Hungarian solution is the true global episode optimum (no later rounds for myopia to lose), so its ceiling claim is exactly true. And with four arms and four tasks there are only 24 possible matchings, so every allocator's choice is ranked against the enumerated set and scored by **exact regret in ticks** using the timing model. This is the one place regret is computable, because everywhere else the decision space is too entangled to enumerate. The **batch-VLM condition lives only here**: the model emits all four assignments in one inference and is ranked on the same 24-matching scale as the sequential VLM. The format burden is small enough (four assignments) that output difficulty is not a plausible confound, which is exactly why the full-episode batch VLM was rejected (there the confound is unremovable). Cost: about ten one-round episodes, one API call each.

## 6. Experimental design

### The manipulated variable is constraint pressure, not the allocator alone

Revision 1 held the environment fixed and varied only the allocator, which cannot answer a question about when capability reasoning matters. Revision 2 is a two-factor design: **constraint pressure (3 tiers) x allocator (6 columns)**, outcomes measured at both layers. Scenario tiering by difficulty is near-universal in the comparison literature (SMART-LLM, COHERENT, DEXTER-LLM) and was recommended in our own baseline review.

- **Tier 0, unconstrained.** Only objects every arm can handle (grasp_m at or below 0.08 m, mass at or below 3 kg, not delicate). Capability reasoning is unnecessary by construction. New work: one object subset and layout, validated by the existing layout checker.
- **Tier 1, moderate.** The designed layout L1 (frozen, validated). Mixed shared and specialist tasks.
- **Tier 2, scarce.** The capability-trap and relay-heavy layouts L4 and L3 (frozen, validated), regraded so that **traps are the explicit, counted unit of difficulty**.

**Trap definition.** A trap is a decision point at which (a) exactly one idle-or-soon-idle arm can complete some queued task T_scarce, (b) that arm is locally attractive (nearest capable) for a different, shared task T_shared, and (c) at least one other arm can take T_shared. Preserving the scarce arm is the correct choice; spending it is legal but wrong. Traps are counted per layout at design time, and each allocator's **trap resolution rate** (fraction of traps where the scarce arm was preserved) is computed from the existing decision logs. Relay reasoning is folded into Tier 2 rather than a separate experiment: a required relay is the limiting case of scarcity (no single arm qualifies).

### Experiments

- **E0, pilot gate (run first, before any API spend).** random-valid and b2 on Tier 2 only, 5 repetitions each. About 10 GPU-only episodes. Decision rule: if the floor-to-ceiling spread does not exceed the measured noise (Section 8), the tiers are redesigned before the main experiment runs. This converts H1 from a hope into a gate.
- **E1, main comparison.** All tiers x all columns. Classical columns (random, b1, b2) at 10 repetitions; VLM columns at 5. Identical layouts and seeds across all columns (paired design).
- **E2, eligibility ablation.** vlm1 with --eligible-arms across all three tiers, 5 repetitions. Turns the existing single-layout ablation into a dose-response curve: the effect should be near zero at Tier 0 and largest at Tier 2.
- **E3, backbone check.** vlm1 on a second Qwen-family model, Tier 1 only, 5 repetitions. With a negative headline result, a single-model claim is indefensible; one additional backbone changes the permissible verb from "this VLM" toward a bounded generalisation, and the audit found backbone swaps are now standard practice (DEXTER-LLM tests four).
- **E4, noop ablation.** vlm1 with and without the discretionary wait, Tier 2 only (where "wait for the only capable arm" is a real strategy), 5 repetitions. Turns the observational 46% noop rate into a controlled number: the model's waiting cost or saved X ticks against the same model forced to act. Noop-off means work-conserving (assign if any legal assignment exists, wait only when none does), which also removes the single action-space asymmetry between the VLM and the classical baselines. About 10 API episodes.
- **Boundary cell (E-B).** All columns plus the batch-VLM condition on the one-shot instance (Section 5.1), 10 seeds. Exact per-decision regret against the enumerated 24 matchings.
- **Optional robustness annex (only if the timeline allows).** One mixed-disruption profile, b1 and vlm1, Tier 1, 5 repetitions. Reported as a robustness check, explicitly not as a disruption-recovery evaluation.

### Budget

Approximately 90 GPU-only episodes (including the pilot) and about 50 API-bound episodes, roughly 140 total. Comparable literature uses 3 to 20 repetitions per scenario; this plan sits inside accepted practice and inside the remaining timeline.

## 7. Metrics

**Proposal layer (characterises the model alone; leads the results chapter).**

- P_raw_validity: fraction of first proposals the validator accepts.
- P_rejected_by_cause, with capability split by binding limit (grasp, payload, delicate).
- P_missed_necessity: relay-requiring tasks the model failed to route.
- Noop rate and watchdog firings: use and misuse of the idling action only the VLM possesses.

**Executed layer (compares all columns on equal, guard-enforced feasibility).**

- M1 completion; M2 makespan, also reported as a gap above the analytical lower bound; D1 travel; U4 idle fraction.
- Trap resolution rate (new; Section 6).
- Decision agreement rate (new, costs zero episodes): on identical states, how often the VLM chooses the same assignment b1 would, and b2 would. Answers "is the model adding anything" independently of makespan.

**Diagnostics (reported, not headline).** M8 blocked ticks, M9 pad wait, D6 noop rate by round, per-arm utilisation U1-U3.

## 8. Statistical plan

- Measured noise: repeated vlm1 runs on identical conditions gave makespans of 2636, 2910, 2637, a standard deviation near 160 ticks. Unpaired comparisons at n = 5 therefore resolve differences of roughly 300 ticks and nothing smaller.
- **Paired seeds.** Every column runs identical layouts and seeds; comparisons use per-seed paired differences, removing layout variance from every contrast. This is the largest single power gain and costs nothing.
- **Asymmetric repetitions.** GPU-only columns run 10 repetitions, API columns 5. Tighter floor and ceiling at unchanged API cost.
- **Trend tests.** H2 through H4 are dose-response claims across three tiers; a trend across tiers uses all episodes per column in one test and is more powerful than any pairwise contrast.
- Proposal-layer effects are large counts against small noise (9/6/7 versus 3) and do not face the power problem.
- Confidence intervals on all reported differences. The audit found almost no LLM-MRS paper reports them; this is a differentiator, not an overhead.

## 9. Design rationale: objections raised during scoping, and how the design answers them

This section records, deliberately, the concerns raised while converging on this scope, because each one produced a design feature and an examiner may raise the same ones.

**A. "The problem is XD [ST-SR-TA] but the baselines are ND [ST-SR-IA] iterated, so the comparison is mismatched."**
The treatment is also ND [ST-SR-IA] iterated: the VLM receives one state, proposes one assignment, and has no memory, durations or schedule. Controls must match the treatment, not the problem; a genuinely time-extended baseline would win for reasons unrelated to capability reasoning and would confound the experiment in its favour. The XD structure (zone locks, relay precedence) is enforced identically for every column by the coordinator beneath the allocators. The cost of the class itself is measured against the analytical lower bound rather than ignored. (Sections 2, 5, 7.)

**B. "b2 solves jointly while the VLM commits sequentially, so the protocol is unfair."**
The columns differ on two axes, information and commitment, and only commitment differs: every VLM consult contains the same complete board b2's cost matrix is built from. Sequential commitment with full replanning is the deployment-faithful use of an LLM allocator, and joint commitment is what "optimal" means for b2; equalising either would destroy the instrument. Any b2 advantage is attributed in the text to joint versus sequential commitment on shared information, never to information the VLM lacked. (Section 5.)

**C. "Non-reasoning methods make no mistakes, so the comparison is rigged."**
True only for legality mistakes, which classical methods avoid by construction because their constraint check is code. Quality mistakes (legal but bad assignments) are made by every column: random maximally, b1 constantly (greedy), b2 across rounds (myopic). The guard forces every executed allocation to be legal for every column, so the executed layer compares quality mistakes only, on equal terms; the proposal layer is not a competition and has no baseline on purpose. The asymmetry is the subject: classical allocators have constraints as code, the VLM has constraints as text, and the thesis measures whether stated constraints can function like coded ones. (Sections 3, 5, 7.)

**D. "The experiments may not distinguish the allocators."**
Addressed structurally rather than hopefully: the pilot gate E0 measures the floor-to-ceiling dynamic range on the hardest tier for about ten GPU-only episodes before any API spend; paired seeds and asymmetric repetitions raise power at zero API cost; trend tests across tiers use all data in single contrasts; and the fallback is stated in advance: if all columns land within noise even on Tier 2, the dissociation finding stands in its strongest form, with the dynamic-range measurement explaining why, a quantity prior work does not report. (Sections 6, 8.)

**E. "Testing whether a fragile object goes to a Franka is shallow."**
Correct, and the design does not rest on it. Constraint lookup is the floor (H2); the centre is scarcity judgement (H4), measured through counted trap situations that cannot be resolved by lookup and that greedy methods fail by construction. The eligible_arms ablation removes the lookup burden entirely, so trap failures that survive it are pure allocation judgement with the lookup confound surgically removed. (Sections 3, 6.)

**F. "Event-driven, assign-when-idle dispatch means no allocator explores its full power."**
The class is work-conserving online dispatch, and its restriction is bounded, not open-ended: greedy list scheduling is within a factor of two of the optimal makespan (Graham 1966), and the residual gap is measured against the lower bound per column. The one allocator not confined to the class is the VLM, whose noop is a deliberate idling action used in practice (a 46 percent noop rate was observed); whether the strictly larger action space is used well is itself measured. Event-driven dispatch is additionally the deployed standard for cells whose schedules are invalidated by stochastic execution. (Sections 2, 7, 9F.)

**G. "Why these allocators and not others?"**
Each column is an instrument for a quantity the design requires (Section 5). Exclusions, with grounds recorded in the baseline adequacy review: the repeated auction b3 answered a disruption-regime question that is no longer in scope; CBBA degenerates to greedy bundle construction under a centralised state with four fully connected arms (Choi et al. 2009); learning-based allocators change the question from pretrained to trained; the offline CP-SAT oracle is retained as a stretch goal only, to check how far b2's per-round ceiling sits from the clairvoyant ceiling on Tier 2.

## 10. Changes from revision 1

- Six research questions and six experiments reduced to one RQ, five hypotheses, three experiments plus a pilot gate. Temporal coordination is removed as an RQ (the architecture deliberately gives the model no duration information, so the capability is absent by construction); disruption recovery is demoted to an optional robustness annex; relay reasoning is folded into Tier 2; the vision question is retained as a free contrast inside E1 with the state-degradation scenario (old E6) deleted.
- The environment becomes the manipulated variable (three constraint-pressure tiers) instead of being held fixed.
- random-valid is promoted from "planned" to required; b2 gains a MiniMax objective so it bounds the reported metric.
- Proposal-layer metrics are promoted from diagnostics to the primary results table.
- The robot specification table in revision 1 is wrong and must be regenerated from cell_config: UR10 max grasp is 0.14 m (not 0.28) with 10 kg payload; Franka max grasp is 0.08 m (not 0.10) with 3 kg payload; there is no minimum-grasp column in the code. The object table derived arm compatibility from maximum dimension instead of the code's grasp_m and is wrong for at least four objects: mug, mug2 (0.081 m) and wood_block (0.09 m) are UR-only, and power_drill is Franka-graspable (it is in fact the only object franka_s can complete). Both tables are to be regenerated by script from cell_config, never edited by hand. The workspace has five exchange pads, not two.

## 11. Work items to lock before E0

1. random-valid allocator (reuses the rule allocator's feasibility check; deterministic seeding). Small.
2. b2 MiniMax objective variant, verified against the exhaustive solver in the existing harness. Small.
3. Tier 0 object subset and layout, validated by the existing layout checker. About a day.
4. Trap counter in the layout definitions and trap resolution rate in analyze.py. About two days.
5. Timing calibration (tool already delivered) and the b2 cost-in-ticks variant, steps 1 to 3 only; no time information enters the VLM state.
6. Fix the relay wording contradiction in the eligible_arms R3 (an empty list currently forbids every arm while R5 demands a pad leg without naming a capable arm for it).
7. Finish the eligibility ablation seeds 1 and 2 on L1.
8. Regenerate both specification tables from cell_config by script.

Items 1, 2 and 3 gate E0. Items 4 through 8 gate E1.
