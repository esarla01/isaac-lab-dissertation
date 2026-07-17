"""Episode logger: one machine-readable JSON file per run.

Terminal output does not survive 300 experiment runs; files do. Every run
writes a single JSON containing: run identity (seed, allocator, condition,
prompt version, date), final metrics, the allocator's full decision log,
and each task's life story (submitted / claimed / done ticks, provenance
of arm and destination choices).

Usage:
    logger = EpisodeLogger(seed=0, allocator="vlm", condition="A",
                           prompt_version="2026-07-11")
    ... run the episode ...
    path = logger.finish(coord, alloc=alloc,
                         extra_metrics={"sorted_correct": 8, "total": 8})
"""

import json
import os
import time


class EpisodeLogger:
    def __init__(self, out_dir="out", **meta):
        self.out_dir = out_dir
        self.meta = dict(meta)
        self.meta.setdefault("started_utc",
                             time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.events = []                 # optional free-form notes

    def note(self, **entry):
        """Record a free-form event (e.g. an applied disruption)."""
        self.events.append(entry)

    @staticmethod
    def _task_record(t):
        wait = (t.claim_tick - t.submit_tick
                if t.claim_tick is not None and t.submit_tick is not None
                else None)
        return {
            "id": t.id, "object": t.obj,
            "dest": list(t.dest) if t.dest is not None else None,
            "dest_by": t.dest_by,
            "arm": getattr(t, "arm", None),
            "done": t.done, "failed": t.failed, "attempts": t.attempts,
            "submit_tick": t.submit_tick, "claim_tick": t.claim_tick,
            "done_tick": t.done_tick, "wait_ticks": wait,
        }

    def finish(self, coord, alloc=None, extra_metrics=None, filename=None):
        tasks = [self._task_record(t) for t in coord.pool]
        waits = [t["wait_ticks"] for t in tasks if t["wait_ticks"] is not None]
        metrics = {
            "makespan_ticks": coord.m.makespan_ticks,
            "blocked_ticks": dict(coord.m.blocked),
            "blocked_ticks_total": sum(coord.m.blocked.values()),
            "completed_legs": dict(coord.m.completed),
            "requeued": coord.m.requeued,
            "tasks_done": sum(1 for t in coord.pool if t.done),
            "tasks_failed": sum(1 for t in coord.pool if t.failed),
            "wait_ticks_mean": (sum(waits) / len(waits)) if waits else None,
            "wait_ticks_max": max(waits) if waits else None,
        }
        if extra_metrics:
            metrics.update(extra_metrics)
        if alloc is not None and alloc.stats.get("calls"):
            metrics["model_latency_ms_mean"] = round(
                alloc.stats.get("latency_ms_total", 0.0)
                / alloc.stats["calls"], 1)
        # arm-arm proximity instrumentation, when the coordinator has it
        if hasattr(coord, "min_pair_dist") and coord.min_pair_dist:
            metrics["min_arm_distance_m"] = dict(coord.min_pair_dist)
        if hasattr(coord, "prox_events"):
            self.events.extend(coord.prox_events)
        data = {"meta": self.meta, "metrics": metrics, "tasks": tasks,
                "events": self.events,
                "lock_ledger": (coord.locks.ledger
                                if hasattr(coord.locks, "ledger")
                                else [])}
        if alloc is not None:
            data["allocator"] = {"stats": dict(alloc.stats),
                                 "log": list(alloc.log)}
        os.makedirs(self.out_dir, exist_ok=True)
        if filename is None:
            tag = self.meta.get("allocator", "run")
            stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            filename = f"episode_{tag}_{stamp}.json"
        path = os.path.join(self.out_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        print(f"[log] episode written to {path}")
        return path