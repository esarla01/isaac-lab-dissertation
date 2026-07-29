# Logging and tracing contract: LOCKED 2026-07-26 (schema v4)

Locked files (frozen for E1-E6; md5s in MANIFEST_v1.txt):

| file | role |
|---|---|
| `instrumentation/episode_logger.py` | writes the episode JSON (schema v4) |
| `core/decision/vlm_allocator.py` (log/stats/audit parts) | decision log, stats, consult audit trail |
| `core/control/tasks.py` (Metrics + `event()`) | counters and typed events |
| `analysis/trace_episode.py` | reads the above into a human story |

## The rule

**Additive only.** Never rename a field, never remove one, never change a
field's meaning or units. New fields are allowed and must be
getattr-guarded so older producers still write valid episodes. Any
addition bumps `meta.schema_version` and adds a line to the table below
plus a check in `harness/h_logging_lock.py`, which is the executable
form of this contract.

## Episode JSON

### meta
seed, layout, allocator (b1|b2|vlm1|vlm2), condition (A|V|null),
disruptions (profile name), prompt_version, scene, objects (count),
schema_version, started_utc, finished_utc, verdict.

### summary
verdict, sorted ("11/11"), makespan_ticks, tasks_done, tasks_failed,
requeued, contended_claims, blocked_ticks_total, events_summary
(type -> count).

### objects (one per scene object)
name, category, dist_cm, sorted, **spawn_xy** (reach ground truth for
M3/M6/M7).

### per_arm (one per arm)
completed_legs, blocked_ticks, **travel_m** (D1).

### tasks (one per task record, legs included)
id, object, dest, dest_by (given|model|oracle|rule), arm, done, failed,
attempts, submit_tick, claim_tick, done_tick, wait_ticks, kind
(primary|handover_leg), waiting_on, required_zones.

### events (tick-sorted, typed)
type in {disruption, handover_wait, place_fallback, tick_limit,
proximity, arm_idle, note}; every event carries tick; disruption events
carry kind and the affected object/arm/coordinates (M10, M12).

**arm_idle (v3)**: emitted the tick an arm actually reaches IDLE, i.e.
becomes assignable. A task's done_tick is NOT that moment: after the
done stamp the arm still rises (PRE_TUCK) and folds (SETTLING), and the
coordinator refuses to assign work until the fold verifies (a documented
scar: claiming mid-fold stalled three episodes). Without this event an
offline reader cannot tell "task finished" from "arm available"; with
it, trace_episode shows BUSY / RESETTING / IDLE exactly as the
coordinator sees them. Uniform across all allocator columns.

### locks
ledger (every acquire/reserve/unreserve/release with tick, zone, arm)
and by_zone rollup.

### metrics
wait_ticks_mean, wait_ticks_max, sorted_correct, sorted_total,
model_latency_ms_mean, min_arm_distance_m, **travel_m_total** (D1),
**pad_wait_by_pad** and **pad_wait_ticks_total** (M9).

### allocator
stats: calls, valid_first, valid_after_feedback, fallback, noop, errors,
rule_assigned, oracle_resolved, unnecessary_pad, region_mismatches,
latency_ms_total (B2: replans, assignments, relays).

log: one entry per decision.
- common: round, result, latency_ms
- valid_first / valid_after_feedback: task_id, arm, arm_by, dest_by,
  via_pad, reason, regions_declared, regions_required, region_mismatch,
  unnecessary_pad, **rejected[]**
- fallback: **rejected[]**, last_reason
- rule_assigned: task_id, arm, arm_by, dest_by, repeats
- noop: **reason** (what it is waiting for; RQ4), **attempt** (which
  attempt it answered on), **rejected[]** (v4). A noop reached on the
  SECOND attempt was preceded by a refused proposal; dropping those hid
  9 proposals per episode, inflated first-pass validity, and disguised
  corrected retreats as proactive waiting.
- error: detail
- B2: idle, matrix, matching, total_cost, relays, repeats

**rejected[]** (per attempt): attempt, task_id, arm, via_pad, **basket**
(v4: the destination the model named on a sorting task, without which an
offline audit cannot tell WHICH delivery was refused), model_reason,
rejected_because, unparseable. This is what makes model
-level relay recall (RQ3) computable: a rejection reading "a handover
pad is needed" is a missed-necessity event attributable to a proposal.

## Consult audit trail (VLM runs, `out/<stem>_frames/`)
`consult_NNN_roundR.png`: the exact image sent to the API.
`consults.jsonl`: seq, round, condition, image_file, messages (the full
prompt; the image block is replaced by its filename, so no base64).
One record per consult, in order, joined 1:1 to decision-log entries
whose result is valid_first / valid_after_feedback / fallback / noop /
error (rule_assigned consumes no consult).

## Metric to field map

| metric | source |
|---|---|
| M1 completion | metrics.sorted_correct / sorted_total |
| M2 makespan | summary.makespan_ticks |
| M3 gap to bound | M2 minus bound from task claim/done cycles + spawn_xy |
| M4 capability-feasible | 1.0 by construction (guard); VLM violations in rejected[] |
| M5 exclusive delay | tasks.wait_ticks for capability-exclusive objects |
| M6/M7 relay precision/recall | tasks.kind + objects.spawn_xy vs rasters; model-level from rejected[] |
| M8 blocked | summary.blocked_ticks_total, per_arm.blocked_ticks |
| M9 pad waiting | metrics.pad_wait_ticks_total, pad_wait_by_pad |
| M10 recovery latency | disruption events -> next done_tick of that object |
| M11 wasted attempts | summary.requeued, tasks.attempts |
| M12 completion under disruption | M1 with meta.disruptions != none |
| D1 travel | per_arm.travel_m, metrics.travel_m_total |
| D2 first-pass validity | stats.valid_first / consult rounds |
| D3 fallback rate | stats.fallback / consult rounds |
| D4 model-authored | (valid_first + valid_after_feedback) vs rule_assigned |
| D5 region accuracy | stats.region_mismatches vs valid decisions |

## Known non-gaps (deliberate)

- Reason strings are model CLAIMS, not ground truth (observed
  confabulation); scored by hand with the pre-registered rubric.
- Recorded MP4s stay raw east-up; only the model's frames are rotated.
- Exact arm poses per round are not in the episode JSON; the consult
  audit trail holds the state the model actually saw.
