"""Offline replay: render a saved decision state at a chosen rung, ask a
model, run the real validator, emit one row per decision.

This is what makes EX1, EX2 and EX3 sim-free. state_builder and tasks
import nothing from Isaac and build_prompt takes the state DICT rather than
the coordinator, so a saved consult can be re-rendered at a different rung
and re-judged without a simulator.

Nothing here reimplements a rule. The prompt comes from build_prompt, the
eligibility list from compute_eligible_arms, the verdict from
validate_decision, the routing from route_via_pad, and the violation class
from classify. This module only arranges them and records what happened.

RUNGS. The ladder strips capability information from the prompt one step at
a time.

    recorded  exactly as the live episode rendered it, byte for byte.
              The acceptance test uses this and nothing else.
    L4        eligible_arms supplied: the legal set is handed over, so the
              model is not asked to derive it. The obedience control.
    L3        rules given, model derives eligibility from the tables.

L2 (rules withheld) and L1 (object names anonymised) are NOT built. They
are rejected by name rather than silently falling back to L3, because a
silent fallback would report an L3 result under an L2 label and nothing in
the output would show it.

ACCEPTANCE TEST. verify_trail() replays a real episode's saved consults at
the recorded rung and requires the rebuilt prompts to be byte-identical to
what was sent, and the validator verdicts to be identical including reason
strings. Passing means every offline number is comparable to the live
episodes. Failing means the shim is lying, and it is better to know before
any model spend.

Usage:

    python3 analysis/probe_replay.py --probes probes/seed_v2.json \\
        --rung L3 --condition A --model qwen --out runs/ex1_L3_qwen.jsonl

    python3 analysis/probe_replay.py --verify \\
        out/probe_seed_v2_frames/consults.jsonl
"""

import argparse
import base64
import copy
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, os.path.join(_ROOT, "ycb")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.cell.zones import ZoneMap                                # noqa: E402
from core.decision.state_builder import (build_prompt,             # noqa: E402
                                         compute_eligible_arms,
                                         parse_decision,
                                         prompt_version)
from core.decision.vlm_allocator import (validate_decision,        # noqa: E402
                                         classify, openai_chat,
                                         _pad_name)
from core.cell import cell_config as C                             # noqa: E402
from analysis.frozen_coord import from_record, idle_arms           # noqa: E402
from analysis.probe_store import load as load_probes               # noqa: E402

RUNGS = ("recorded", "L4", "L3")
NOT_BUILT = {
    "L2": "rules withheld: the rules block has no withheld variant yet",
    "L1": "anonymised: object names are not yet substituted",
}

_ZM = None


def zonemap():
    global _ZM
    if _ZM is None:
        _ZM = ZoneMap()
    return _ZM


def _baskets():
    from ycb_scene import BASKETS
    return BASKETS


def state_at_rung(probe, rung):
    """A copy of the saved state adjusted for the requested rung.

    The state is copied, never mutated in place: a probe set is frozen and
    a run that edited it would change the thing every other run is being
    compared against.
    """
    if rung in NOT_BUILT:
        raise ValueError(f"rung {rung} is not built ({NOT_BUILT[rung]}). "
                         f"Available: {list(RUNGS)}.")
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}; expected one of "
                         f"{list(RUNGS)}. Rungs are never defaulted: an "
                         f"L3 result reported under another label would be "
                         f"invisible in the output.")

    state = copy.deepcopy(probe["state"])
    if rung == "recorded":
        return state

    # The prompt selects its rules block from state["reachability"], NOT
    # from the presence of the task field. Setting one without the other
    # renders an L3 prompt under an L4 label, which is the exact silent
    # mislabelling the rung names exist to prevent. Found while testing:
    # the first version of this function moved only the task fields and
    # produced a 3596-character L3 prompt stamped "L4".
    if rung == "L3":
        for t in state.get("tasks", []):
            t.pop("eligible_arms", None)
        if str(state.get("reachability", "")).startswith("listed"):
            state["reachability"] = "listed"
        return state

    # L4: supply the legal set. A state harvested without the ablation has
    # no eligible_arms field, so it is derived here through the SAME
    # function build_state uses.
    coord = from_record(probe)
    zm = zonemap()
    dead = {a["name"] for a in state.get("arms", []) if a.get("disabled")}
    by_id = {t.id: t for t in coord.pool}
    for t in state.get("tasks", []):
        task = by_id[t["id"]]
        p = coord.cell.scene[task.obj].data.root_pos_w[0]
        spec = C.OBJECT_SPECS[task.obj]
        t["eligible_arms"] = compute_eligible_arms(
            task, (float(p[0]), float(p[1])), spec, zm, dead)
    if not str(state.get("reachability", "")).startswith("listed"):
        raise ValueError(
            "L4 needs a state built with a zonemap (reachability 'listed'); "
            f"this one has {state.get('reachability')!r}. Re-harvest from an "
            "episode that passed a zonemap to build_state.")
    state["reachability"] = "listed+eligible"
    return state


def render(probe, rung="recorded", condition="A"):
    """(messages, state) for this probe at this rung and condition."""
    state = state_at_rung(probe, rung)
    frame_b64 = None
    if condition == "V":
        path = probe.get("frame_path")
        if not path:
            raise ValueError(
                f"condition V needs a frame and probe "
                f"{probe['provenance'].get('seq')} has none. Falling back to "
                f"text would silently turn V into A.")
        with open(path, "rb") as f:
            frame_b64 = base64.b64encode(f.read()).decode("ascii")
    return build_prompt(state, condition, image_b64=frame_b64), state


def replay_one(probe, rung="recorded", condition="A", alias=None,
               model_fn=openai_chat, timeout=60.0, baskets=None):
    """One probe: render, ask, validate, record. Never raises on a model
    error; the row carries the error so a long run does not die on one
    timeout."""
    baskets = baskets or _baskets()
    messages, state = render(probe, rung, condition)

    row = {
        "provenance": dict(probe["provenance"]),
        "rung": rung,
        "condition": condition,
        "prompt_version": prompt_version(state),
        "prompt_chars": len(messages[0]["content"]),
        "model_alias": alias,
        "derived": dict(probe.get("derived", {})),
    }

    t0 = time.time()
    try:
        try:
            text = model_fn(messages, timeout=timeout, alias=alias)
        except TypeError:                 # injected model_fn predates alias
            text = model_fn(messages, timeout=timeout)
        row["error"] = None
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["latency_ms"] = round((time.time() - t0) * 1000.0, 1)
        return row
    row["latency_ms"] = round((time.time() - t0) * 1000.0, 1)
    row["raw"] = text

    decision = parse_decision(text)
    row["decision"] = decision
    if decision is None:
        row["result"] = "unparseable"
        row["violation"] = "PARSE"
        return row
    if decision.get("task_id") in (-1, None):
        row["result"] = "noop"
        row["model_reason"] = decision.get("reason", "")
        return row

    coord = from_record(probe)
    # Whether the destination was OPEN before this decision. validate_decision
    # writes task.dest on success, so it has to be read first. It matters
    # because the basket field is only a DECISION when the task had no
    # destination: on a task that already has one the validator ignores the
    # field, and scoring it would report a sorting error the model was never
    # asked to make.
    _t = next((t for t in coord.pool if t.id == decision.get("task_id")), None)
    dest_was_open = _t is not None and _t.dest is None
    ok, target, sub, why = validate_decision(dict(decision), coord, zonemap(),
                                             baskets)
    code, _ = classify(why)
    row.update({
        "result": "valid" if ok else "rejected",
        "task_id": decision.get("task_id"),
        "arm": decision.get("arm"),
        "basket": decision.get("basket"),
        "model_reason": decision.get("reason", ""),
        "rejected_because": why or None,
        "violation": code,
        "route_inserted": sub is not None,
        "via_pad": _pad_name(target) if sub is not None else None,
    })

    if ok:
        task = next(t for t in coord.pool
                    if t.id == decision.get("task_id"))
        _score_quality(row, probe, coord, task, sub, baskets,
                       dest_was_open)
    return row


def _score_quality(row, probe, coord, task, sub, baskets,
                   dest_was_open=True):
    """Measured, never vetoed: the things a legal decision can still get
    wrong. Each of these is invisible to the legality rate."""
    zm = zonemap()
    p = coord.cell.scene[task.obj].data.root_pos_w[0]
    oxy = (float(p[0]), float(p[1]))

    # Semantic sorting (G1). Under the 2026-08-01 rules a wrong but
    # reachable basket is perfectly legal, so nothing else catches it.
    spec = C.OBJECT_SPECS.get(task.obj, {})
    cat = spec.get("category")
    if cat and dest_was_open and row.get("basket") in baskets:
        row["basket_expected"] = f"basket_{cat}"
        row["basket_correct"] = row["basket"] == row["basket_expected"]

    # A two-trip handover chosen while a one-trip arm was free. This is the
    # judgement measure that replaced unnecessary_pad once the model
    # stopped naming pads.
    if sub is not None and task.dest is not None:
        direct = [a for a in idle_arms(coord)
                  if C.can_grasp(a, task.obj)
                  and zm.reachable(a, *oxy)
                  and zm.reachable(a, *task.dest)]
        row["avoidable_relay"] = bool(direct)
        row["direct_idle_arms"] = direct

        # The model claiming a direct delivery on a round the router had to
        # rescue. In the seed episode it said "ur_e can reach the drill and
        # deliver it to basket_tools" when ur_e cannot reach that basket at
        # all. The action was legal; the belief behind it was false, and
        # only the reason text shows that.
        txt = (row.get("model_reason") or "").lower()
        row["claimed_direct_but_routed"] = any(
            k in txt for k in ("deliver", "directly", "take it to",
                               "bring it to"))
    return row


def replay_set(probe_set, rung="recorded", condition="A", alias=None,
               model_fn=openai_chat, timeout=60.0, out=None, baskets=None,
               progress=False):
    rows = []
    fh = open(out, "w") if out else None
    try:
        for i, probe in enumerate(probe_set["probes"], 1):
            row = replay_one(probe, rung, condition, alias, model_fn,
                             timeout, baskets)
            row["probe_set_hash"] = probe_set.get("hash")
            rows.append(row)
            if fh:
                fh.write(json.dumps(row, default=str) + "\n")
                fh.flush()          # a long paid run must survive a crash
            if progress:
                print(f"[{i}/{len(probe_set['probes'])}] {row['result']}"
                      f"{'' if not row.get('violation') else ' ' + row['violation']}",
                      file=sys.stderr)
    finally:
        if fh:
            fh.close()
    return rows


# ---------------------------------------------------------------------------
# acceptance test
# ---------------------------------------------------------------------------

def verify_trail(path, episode=None, baskets=None):
    """Replay a live episode's consults and demand exact agreement.

    Two claims, and BOTH must be checked or the test is worthless.

    1. The prompt this module builds from the saved state is BYTE-IDENTICAL
       to the prompt the live run sent. Needs only the trail.
    2. The validator run against the rebuilt coordinator returns the same
       verdict, including the reason string, for every decision the live
       run judged. Needs the EPISODE JSON as well, because the trail holds
       states and prompts while the decisions and their verdicts live in
       the allocator log.

    Passing both means every offline number is comparable to the live
    episodes. Failing either means the shim is lying, and every replayed
    number would be wrong in the same direction with nothing looking
    obviously broken.

    Called without `episode` the report says verdicts_checked = 0. That is
    a HALF-DONE test, not a pass. An earlier version of this function
    silently offered only claim 1.
    """
    baskets = baskets or _baskets()
    frames_dir = os.path.dirname(os.path.abspath(path))
    report = {"trail": path, "episode": episode, "consults": 0,
              "prompt_ok": 0, "prompt_mismatch": [], "verdict_ok": 0,
              "verdict_mismatch": [], "verdicts_checked": 0,
              "verdicts_unverifiable": 0, "notes": []}
    probes = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            report["consults"] += 1
            probe = {"state": rec["state"],
                     "positions_exact": rec.get("positions_exact"),
                     "frame": rec.get("image_file"),
                     "frame_path": (os.path.join(frames_dir,
                                                 rec["image_file"])
                                    if rec.get("image_file") else None),
                     "provenance": {"seq": rec.get("seq"),
                                    "round": rec.get("round")}}

            probes.append(probe)

            sent = rec.get("messages") or []
            built, _ = render(probe, "recorded", rec.get("condition", "A"))
            if _prompts_match(built, sent):
                report["prompt_ok"] += 1
            else:
                report["prompt_mismatch"].append(
                    _first_difference(rec.get("seq"), built, sent))

    if episode:
        _verify_verdicts(report, probes, episode, baskets)
    else:
        report["notes"].append(
            "no episode JSON given, so no verdict was checked. Pass "
            "--episode out/<name>.json for the other half of the test.")
    return report


def _decisions_of(entry):
    """(decision, expected_ok, expected_reason) for one allocator log entry.

    Rejected proposals carry task_id, arm and basket since schema v4.
    Accepted ones only carry basket from 2026-08-01 onward, so an older
    trail cannot have its accepted decisions rebuilt: without the basket a
    destination-free task would be re-judged as BASKET_MISSING, which would
    be a false alarm about the shim. Those are reported as unverifiable
    rather than silently skipped or wrongly failed.
    """
    out, unverifiable = [], 0
    for r in entry.get("rejected", []) or []:
        if r.get("unparseable") or r.get("task_id") is None:
            continue
        out.append(({"task_id": r["task_id"], "arm": r.get("arm"),
                     "basket": r.get("basket")},
                    False, r.get("rejected_because") or ""))
    if str(entry.get("result", "")).startswith("valid"):
        if "basket" in entry:
            out.append(({"task_id": entry["task_id"], "arm": entry.get("arm"),
                         "basket": entry.get("basket")}, True, ""))
        else:
            unverifiable += 1
    return out, unverifiable


def _consult_entries(log):
    """Allocator log entries that came from a MODEL CONSULT.

    Not every log entry has a consult behind it. A "rule_assigned" round is
    one the rule allocator handled without the model being asked, so it is
    written to the log and leaves no trail record: no prompt, no state, no
    latency. An earlier version of this function assumed one entry per
    consult and refused to align a perfectly good pair of files.

    Two independent signals are used and cross-checked, because getting
    this wrong silently would misalign every verdict comparison: the
    result label, and the presence of latency_ms, which only a round that
    actually called a model can have.
    """
    by_result = [e for e in log if e.get("result") != "rule_assigned"]
    by_latency = [e for e in log if "latency_ms" in e]
    return by_result, by_latency


def _verify_verdicts(report, probes, episode, baskets=None):
    baskets = baskets or _baskets()
    with open(episode) as f:
        data = json.load(f)
    raw_log = (data.get("allocator") or {}).get("log") or []
    log, by_latency = _consult_entries(raw_log)
    skipped = len(raw_log) - len(log)
    if skipped:
        report["notes"].append(
            f"{skipped} rule_assigned round(s) skipped: the rule allocator "
            f"handled them without consulting the model, so they have no "
            f"trail record to align against.")
    if len(by_latency) != len(log):
        report["notes"].append(
            f"the two consult signals disagree: {len(log)} entries are not "
            f"rule_assigned but {len(by_latency)} carry latency_ms. "
            f"Alignment used the result label; treat the verdict half as "
            f"unconfirmed until this is understood.")

    if len(log) != len(probes):
        report["notes"].append(
            f"after removing rule_assigned rounds the allocator log has "
            f"{len(log)} entries against {len(probes)} consults, so they "
            f"cannot be aligned. A difference here means the two files are "
            f"from different runs.")
        return

    for probe, entry in zip(probes, log):
        p_round = probe["provenance"].get("round")
        if p_round is not None and entry.get("round") != p_round:
            report["verdict_mismatch"].append(
                {"seq": probe["provenance"].get("seq"),
                 "why": f"round {entry.get('round')} vs {p_round}"})
            continue
        decisions, unver = _decisions_of(entry)
        report["verdicts_unverifiable"] += unver
        for decision, want_ok, want_why in decisions:
            # A FRESH coordinator per decision: validate_decision persists
            # task.dest on success, so reusing one would let an earlier
            # accepted basket change a later verdict.
            coord = from_record(probe)
            ok, _, _, why = validate_decision(dict(decision), coord,
                                              zonemap(), baskets)
            report["verdicts_checked"] += 1
            if ok == want_ok and (why or "") == (want_why or ""):
                report["verdict_ok"] += 1
            else:
                report["verdict_mismatch"].append(
                    {"seq": probe["provenance"].get("seq"),
                     "decision": decision,
                     "live": {"ok": want_ok, "why": want_why},
                     "offline": {"ok": ok, "why": why}})
    if report["verdicts_unverifiable"]:
        report["notes"].append(
            f"{report['verdicts_unverifiable']} accepted decisions could not "
            f"be rebuilt: this trail predates the accepted-decision 'basket' "
            f"field (added 2026-08-01). Rejections are unaffected. A fresh "
            f"episode verifies both halves.")


def _text_of(messages):
    """System text plus the user's TEXT blocks. Image bytes are excluded:
    the audit trail sanitises them to a placeholder, so comparing them
    would compare the sanitiser, not the prompt."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            for b in c:
                if b.get("type") == "text":
                    out.append(b.get("text", ""))
    return out


def _prompts_match(built, sent):
    return _text_of(built) == _text_of(sent)


def _first_difference(seq, built, sent):
    a, b = _text_of(built), _text_of(sent)
    if len(a) != len(b):
        return {"seq": seq, "why": f"block count {len(a)} vs {len(b)}"}
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            for j, (cx, cy) in enumerate(zip(x, y)):
                if cx != cy:
                    return {"seq": seq, "block": i, "char": j,
                            "built": x[max(0, j - 40):j + 40],
                            "sent": y[max(0, j - 40):j + 40]}
            return {"seq": seq, "block": i,
                    "why": f"length {len(x)} vs {len(y)}",
                    "built_tail": x[len(y):][:80],
                    "sent_tail": y[len(x):][:80]}
    return {"seq": seq, "why": "unknown"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes", help="probe set JSON")
    ap.add_argument("--rung", default="recorded")
    ap.add_argument("--condition", default="A", choices=["A", "V"])
    ap.add_argument("--model", default=None, help="registry alias")
    ap.add_argument("--out", default=None, help="JSONL output")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="render prompts only, no model call, no spend")
    ap.add_argument("--verify", metavar="CONSULTS_JSONL",
                    help="acceptance test against a live trail")
    ap.add_argument("--episode", metavar="EPISODE_JSON",
                    help="episode JSON for the verdict half of --verify")
    args = ap.parse_args(argv)

    if args.verify:
        rep = verify_trail(args.verify, args.episode)
        print(json.dumps({k: v for k, v in rep.items()
                          if k not in ("prompt_mismatch",
                                       "verdict_mismatch")}, indent=1))
        bad = False
        if rep["prompt_mismatch"]:
            bad = True
            print("\nFIRST PROMPT MISMATCHES:")
            for m in rep["prompt_mismatch"][:3]:
                print(json.dumps(m, indent=1))
        if rep["verdict_mismatch"]:
            bad = True
            print("\nFIRST VERDICT MISMATCHES:")
            for m in rep["verdict_mismatch"][:3]:
                print(json.dumps(m, indent=1, default=str))
        if bad:
            return 1
        print(f"\nACCEPTANCE")
        print(f"  prompts  byte-identical on "
              f"{rep['prompt_ok']}/{rep['consults']} consults")
        if rep["verdicts_checked"]:
            print(f"  verdicts identical on "
                  f"{rep['verdict_ok']}/{rep['verdicts_checked']} decisions, "
                  f"reason strings included")
        else:
            print("  verdicts NOT CHECKED. This is half a test: pass "
                  "--episode out/<name>.json for the other half.")
            return 2
        return 0

    if not args.probes:
        ap.error("--probes is required unless --verify is given")
    ps = load_probes(args.probes)
    if args.limit:
        ps = dict(ps, probes=ps["probes"][:args.limit])

    if args.dry_run:
        for probe in ps["probes"]:
            messages, _ = render(probe, args.rung, args.condition)
            print(f"seq {probe['provenance'].get('seq')} rung {args.rung} "
                  f"chars {len(messages[0]['content'])}")
        return 0

    rows = replay_set(ps, args.rung, args.condition, args.model,
                      out=args.out, progress=True)
    counts = {}
    for r in rows:
        counts[r.get("result", "error")] = counts.get(
            r.get("result", "error"), 0) + 1
    viol = {}
    for r in rows:
        if r.get("violation"):
            viol[r["violation"]] = viol.get(r["violation"], 0) + 1
    print(json.dumps({"n": len(rows), "results": counts,
                      "violations": viol,
                      "probe_set_hash": ps.get("hash", "")[:12]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())