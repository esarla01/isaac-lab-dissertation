# YCB Object Set Proposal (measured, for sign-off)

All dimensions below were **measured in Isaac Sim** (settled, upright pose)
by a probe script, not taken from datasheets. Grasp rule: an arm can grasp
an object if the object's smallest horizontal dimension fits its gripper
span. Franka span 0.08 m, payload 3 kg; UR10 span 0.14 m, payload 10 kg.

## Proposed cast (11 objects, 3 categories)

| object | category | min grasp (m) | who can grasp | note |
|---|---|---|---|---|
| banana | food | 0.039 | Franka only* | *delicate flag, see Q3 |
| mustard bottle | food | 0.058 | anyone | stood upright via authored rotation |
| tomato soup can | food | 0.068 | anyone | |
| gelatin box | food | 0.073 | anyone | |
| potted meat can | food | 0.084 | UR only | 4 mm over Franka span, see Q1 |
| mug | kitchenware | 0.081 | UR only | 1 mm over Franka span, see Q1 |
| bowl | kitchenware | 0.03 (authored) | anyone | rim grasp, see Q2 |
| pitcher | kitchenware | 0.133 | UR only | upright via authored rotation |
| wood block | tool/material | 0.090 | UR only | |
| large clamp | tool | 0.122 | UR only | |
| power drill | tool | 0.05 (authored) | anyone by size; 1.2 kg | handle grasp, see Q2 |

Excluded, kept as exhibit: **cracker box** settles with min dimension
0.164 m, graspable by NO arm in the cell under the box rule.

Real product masses will be authored per object (the auto-computed sim
masses assume solid volume and are wrong for hollow objects).

## Capability structure this produces

- Franka-scarce: the banana (delicate) is servable only by Frankas.
- UR-scarce: five objects servable only by URs.
- Both arm types are therefore scarce for something, so capability-aware
  allocation binds in both directions (not nested UR-dominates-Franka).

## Task: "clear the table"

Every object gets a transport task; destination = its category's basket
(food / kitchenware / tools). Semantic choice is exactly what the VLM must
supply and what rule/market baselines cannot. Scene constraint carried
over: baskets and exchange pads separated by more than the scoring catch
radius.

## Questions needing a decision (Q1-Q6)

1. **Borderline objects.** Mug (0.081) and meat can (0.084) exceed the
   Franka span by 1 and 4 mm. Keep as strict UR-only per the measured
   rule (my recommendation: yes; borderline cases test the model's
   capability reasoning), or relax the span?
2. **Non-convex objects.** Bounding-box grasping is conservative for the
   drill and bowl (box says ungraspable; real grasp is handle/rim). Keep
   them with an authored graspable-feature width plus one methods
   sentence, or drop them?
3. **Delicate flag.** Model the banana as requiring force-controlled
   grasping (Franka-only). This is an authored modelling attribute, not a
   measurement, justified by real gripper force control. Approve?
4. **Oracle fallback in experiments.** When the VLM repeatedly fails a
   sorting decision, the current demo lets an oracle fill the destination.
   Proposal: demos keep it, experiments drop it (tasks then starve
   visibly and are reported), so semantic accuracy is purely the model's.
5. **Affordance ablation.** Measured model errors are dominated by
   coordinate arithmetic (reach feasibility). Proposal: an ablation arm
   where per-task reachable-arm lists (from measured rasters) are added to
   the prompt, quantifying how much allocation error is arithmetic vs
   reasoning.
6. **Gate date.** A calendar date by which core experiments must be
   running; the batch-VLM stretch scope is cancelled if not met.
