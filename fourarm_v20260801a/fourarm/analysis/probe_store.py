"""Probe sets: frozen decision states, versioned and content-hashed.

A probe set is the raw material for EX1, EX2 and EX3. Each record is one
decision point lifted out of an episode's audit trail, carrying everything
needed to re-render the prompt at any rung and re-run the real validator
offline: the state dict, exact object positions, the camera frame, and the
provenance of where it came from.

WHY A CONTENT HASH. Every model experiment is a comparison across rungs,
prompt levels and models over ONE probe set. If the set changes between
runs, the comparison silently stops being paired and nothing in the output
would show it. save() writes the hash, load() recomputes and refuses a set
whose contents no longer match. The hash covers state, positions and
provenance, not the derived counts, so recomputing a metric never
invalidates a frozen set.

WHY LEGAL-OPTION COUNTS ARE COMPUTED AT HARVEST. The 2026-08-01 seed
episode ended 20 noops out of 33 consults, and reading the model's reasons
showed it was right almost every time: for most of those rounds NO legal
assignment existed at all. A state with zero legal options carries no
information about competence, and one with a single option carries very
little, because every allocator scores identically on it. Counting at
harvest turns that from a confound discovered during analysis into a
stratification variable declared in advance. Filtering happens at
selection, never silently: a set records what it excluded and why.

The counts come from the REAL validator over the frozen coordinator, not
from a reimplemented rule. That is slower than a bespoke check and it is
the point: whatever the validator would accept live is what gets counted.

Usage:

    from analysis.probe_store import harvest_trail, save, load, select
    ps = harvest_trail("out/probe_seed_v2_frames/consults.jsonl",
                       source="probe_seed_v2")
    save(ps, "probes/seed_v2.json")
    ps = load("probes/seed_v2.json")
    hard = select(ps, min_legal=2)
"""

import copy
import hashlib
import json
import os
import sys

from core.cell import cell_config as C
from core.cell.zones import ZoneMap
from core.decision.vlm_allocator import validate_decision
from analysis.frozen_coord import from_record, idle_arms

SCHEMA = 1

# Fields that define a probe's IDENTITY. Derived counts are excluded on
# purpose: adding a metric must not invalidate a frozen set.
_HASHED = ("state", "positions_exact", "provenance")

_ZM = None


def _zonemap():
    global _ZM
    if _ZM is None:
        _ZM = ZoneMap()
    return _ZM


def _baskets():
    """The basket table, imported lazily and self-sufficiently.

    ycb_scene is Isaac-free but lives under fourarm/ycb/, which is only on
    sys.path when the caller happens to have put it there. Harnesses do;
    a plain `python3 -c` from fourarm/ does not, and relying on the caller
    is how this module raised ModuleNotFoundError on its first real use.
    The path is derived from THIS file so it holds wherever it is invoked
    from.
    """
    ycb_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "ycb")
    if ycb_dir not in sys.path:
        sys.path.insert(0, ycb_dir)
    from ycb_scene import BASKETS
    return BASKETS


def content_hash(probes):
    """Stable hash over the identity fields of every probe, in order."""
    payload = [{k: p.get(k) for k in _HASHED} for p in probes]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def legal_options(record, baskets=None):
    """Every (task, arm) the REAL validator would accept on this state.

    Returns (pairs, per_task) where pairs is a list of (task_id, arm) and
    per_task maps task_id to the number of arms that work for it.

    A fresh frozen coordinator is built per decision because
    validate_decision persists task.dest on success by design, so a reused
    coordinator would let an earlier accepted basket choice change the
    verdict of a later one.
    """
    baskets = baskets or _baskets()
    zm = _zonemap()
    probe_coord = from_record(record)
    arms = idle_arms(probe_coord)
    open_tasks = [t.id for t in probe_coord.pool
                  if not t.claimed and t.waiting_on is None]
    # For a task with no destination the basket is the model's choice, so
    # an arm counts as legal if ANY basket makes it legal. Trying only the
    # object's own category basket would undercount, and undercounting here
    # would quietly mark decision-rich states as trivial.
    names = list(baskets)

    pairs, per_task = [], {}
    for tid in open_tasks:
        n = 0
        for a in arms:
            accepted = False
            probe = from_record(record)
            t = next(x for x in probe.pool if x.id == tid)
            candidates = [None] if t.dest is not None else names
            for b in candidates:
                fresh = from_record(record)
                ok, _, _, _ = validate_decision(
                    {"task_id": tid, "arm": a, "basket": b},
                    fresh, zm, baskets)
                if ok:
                    accepted = True
                    break
            if accepted:
                n += 1
                pairs.append((tid, a))
        per_task[tid] = n
    return pairs, per_task


def probe_from_consult(rec, source, frames_dir=None, baskets=None):
    """One consults.jsonl record into one probe."""
    frame = rec.get("image_file")
    frame_path = (os.path.join(frames_dir, frame)
                  if frame and frames_dir else None)
    if frame_path and not os.path.exists(frame_path):
        raise ValueError(
            f"consult seq {rec.get('seq')} names frame {frame!r} but "
            f"{frame_path} does not exist. A missing frame must fail loudly: "
            f"replaying it as text-only would silently turn condition V into "
            f"condition A.")

    probe = {
        "state": rec["state"],
        "positions_exact": rec.get("positions_exact"),
        "frame": frame,
        "frame_path": frame_path,
        "provenance": {
            "source": source,
            "seq": rec.get("seq"),
            "round": rec.get("round"),
            "condition": rec.get("condition"),
            "prompt_version": rec.get("prompt_version"),
            "enriched": rec.get("enriched"),
            "eligible": rec.get("eligible"),
            "model": (rec.get("model") or {}).get("model"),
            "model_alias": (rec.get("model") or {}).get("alias"),
        },
    }
    pairs, per_task = legal_options(probe, baskets)
    st = probe["state"]
    probe["derived"] = {
        "n_legal_pairs": len(pairs),
        "legal_pairs": [list(p) for p in pairs],
        "legal_per_task": {str(k): v for k, v in per_task.items()},
        "n_tasks_open": len(per_task),
        "n_tasks_with_choice": sum(1 for v in per_task.values() if v >= 2),
        "n_idle_arms": sum(1 for a in st.get("arms", [])
                           if a.get("state") == "IDLE"
                           and not a.get("disabled")),
        "n_objects": len(st.get("objects", [])),
    }
    return probe


def harvest_trail(path, source=None, baskets=None):
    """Build a probe set from one episode's consults.jsonl."""
    if not os.path.exists(path):
        raise ValueError(f"no such trail: {path}")
    frames_dir = os.path.dirname(os.path.abspath(path))
    source = source or os.path.basename(frames_dir)
    probes = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "state" not in rec:
                raise ValueError(
                    f"{path} line {i} has no 'state'. Trails written before "
                    f"2026-08-01 cannot be replayed; re-run the episode.")
            probes.append(probe_from_consult(rec, source, frames_dir,
                                             baskets))
    return make_set(probes, sources=[source])


def make_set(probes, sources=(), note=""):
    return {"schema": SCHEMA,
            "sources": list(sources),
            "note": note,
            "n": len(probes),
            "hash": content_hash(probes),
            "probes": probes}


def save(probe_set, path):
    probe_set = dict(probe_set)
    probe_set["hash"] = content_hash(probe_set["probes"])
    probe_set["n"] = len(probe_set["probes"])
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(probe_set, f, indent=1, default=str)
    return probe_set["hash"]


def load(path, verify=True):
    """Load a probe set and refuse it if the contents no longer match.

    A silently mutated set turns a paired comparison into an unpaired one
    with nothing in the output to show it, which is the single worst
    failure this module can have.
    """
    with open(path) as f:
        ps = json.load(f)
    if ps.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {ps.get('schema')}, expected "
                         f"{SCHEMA}")
    if verify:
        got = content_hash(ps["probes"])
        if got != ps.get("hash"):
            raise ValueError(
                f"{path}: content hash mismatch. Recorded {ps.get('hash')}, "
                f"recomputed {got}. This set has changed since it was frozen; "
                f"do not compare results across it.")
    return ps


def select(probe_set, min_legal=0, max_legal=None, require_choice=False,
           condition=None, note=""):
    """A filtered subset, recording what was dropped and why.

    Never filters silently. The returned set carries a "selection" block
    naming the criteria and the counts, so a results table can always say
    which states it was computed over.
    """
    kept, dropped = [], 0
    for p in probe_set["probes"]:
        d = p.get("derived", {})
        n = d.get("n_legal_pairs", 0)
        if n < min_legal:
            dropped += 1
            continue
        if max_legal is not None and n > max_legal:
            dropped += 1
            continue
        if require_choice and d.get("n_tasks_with_choice", 0) < 1:
            dropped += 1
            continue
        if condition and p["provenance"].get("condition") != condition:
            dropped += 1
            continue
        kept.append(copy.deepcopy(p))
    out = make_set(kept, sources=probe_set.get("sources", []), note=note)
    out["selection"] = {"from": probe_set.get("hash"),
                        "from_n": len(probe_set["probes"]),
                        "kept": len(kept), "dropped": dropped,
                        "min_legal": min_legal, "max_legal": max_legal,
                        "require_choice": require_choice,
                        "condition": condition}
    return out


def summarise(probe_set):
    """One-line-per-bucket census of how much decision content a set holds."""
    buckets = {}
    for p in probe_set["probes"]:
        n = p.get("derived", {}).get("n_legal_pairs", 0)
        key = "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4+"
        buckets[key] = buckets.get(key, 0) + 1
    return {"n": len(probe_set["probes"]),
            "hash": probe_set.get("hash", "")[:12],
            "legal_pair_buckets": buckets,
            "with_choice": sum(
                1 for p in probe_set["probes"]
                if p.get("derived", {}).get("n_tasks_with_choice", 0) >= 1)}