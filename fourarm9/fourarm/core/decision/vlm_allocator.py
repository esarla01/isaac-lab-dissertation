"""Layer 4: the VLM-backed task allocator.

Drops into the same slot as rule_based_allocate. The coordinator calls
`allocate(task, obj_xy, idle_arms, zonemap)` once per candidate task in an
assignment round; the VLM, however, should look at the whole scene and pick
ONE task and arm per round. So this allocator consults the model once per
round (keyed by a round token the coordinator bumps each tick), caches the
validated decision, and answers the per-task loop consistently with it.

Decision flow per round (the veto with one feedback retry):
  1. build prompt from the current state, call the model
  2. parse + VALIDATE against measured rasters and arm status
  3. if invalid, re-prompt ONCE with the rejection reason appended
  4. if the retry is also invalid (or the model errors / times out),
     fall back to rule_based_allocate for this round
The model can never cause an unsafe or infeasible action: the validator
gates every decision, and the deterministic rule is the floor. Every
outcome is logged, including first-attempt vs post-feedback validity.

The model client reads QWEN_ENDPOINT / QWEN_MODEL / QWEN_API_KEY from the
environment. The key is NEVER stored in code. For tests, pass any callable
as `model_fn` to bypass the network entirely.
"""

import base64
import json
import math
import os
import time
import urllib.request
import urllib.error

from core.cell import cell_config as C
from core.decision.state_builder import (build_state, build_prompt, grab_frame_b64,
                           parse_decision, is_noop, prompt_version)
from core.control.tasks import rule_based_allocate


# ---------------------------------------------------------------------------
# Model client: one function, OpenAI-compatible chat completions.
# ---------------------------------------------------------------------------

def openai_chat(messages, timeout=30.0):
    """POST messages to an OpenAI-compatible endpoint, return reply text.
    Reads endpoint / model / key from the environment. Raises on any
    network or protocol error so the caller can fall back."""
    endpoint = os.environ["QWEN_ENDPOINT"]
    model = os.environ.get("QWEN_MODEL", "qwen-vl-max")
    key = os.environ["QWEN_API_KEY"]
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": 0.0}).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Validation: a model decision must survive this to execute.
# ---------------------------------------------------------------------------

def validate_decision(decision, coord, zonemap, baskets=None):
    """Return (ok, target, subtask, reason). Mirrors what the rule guarantees
    structurally, so a valid model choice and a rule choice are interchangeable.
    For a sorting task (task.dest is None) the decision must name a basket,
    which becomes the effective destination; the validator checks the physics
    of delivering there, NOT whether the basket is semantically right, since
    semantic choice is exactly what the experiment measures.
    reason is a short string when ok is False, for the feedback re-prompt."""
    if decision is None:
        return False, None, None, "reply was not valid JSON"
    tid, arm = decision.get("task_id"), decision.get("arm")

    task = next((t for t in coord.pool if t.id == tid), None)
    if task is None:
        return False, None, None, f"task {tid} does not exist"
    if task.done or task.failed:
        return False, None, None, f"task {tid} is already finished"
    if task.claimed or (task.waiting_on is not None):
        return False, None, None, f"task {tid} is already being handled"
    if arm not in coord.agents:
        return False, None, None, f"unknown arm {arm}"
    ag = coord.agents[arm]
    if ag.state != "IDLE" or ag.arm.disabled:
        return False, None, None, f"arm {arm} is not idle"
    if not C.can_grasp(arm, task.obj):
        return False, None, None, f"arm {arm} cannot grasp object {task.obj}"

    p = coord.cell.scene[task.obj].data.root_pos_w[0]
    obj_xy = (float(p[0]), float(p[1]))

    # Resolve the effective destination. Sorting tasks are born with
    # dest=None and the model must name a basket; the basket's position
    # becomes the destination the physics checks run against, and is also
    # persisted onto the task so requeues keep the semantic choice.
    dest = task.dest
    dest_from_basket = False
    basket = decision.get("basket")
    if dest is None:
        if not baskets:
            return False, None, None, "task has no destination and no baskets exist"
        if basket not in baskets:
            return False, None, None, (f"task {tid} needs a basket choice; "
                                       f"options: {sorted(baskets)}")
        dest = tuple(baskets[basket]["pos"])
        dest_from_basket = True
        # NOTE: task.dest is deliberately NOT written here. It is persisted
        # only on the success returns below. Writing it this early meant a
        # basket named in a REJECTED decision stuck to the task: the retry
        # could never change baskets, and a later rule fallback silently
        # delivered to the model's rejected choice.
    pad = decision.get("via_pad")
    if pad in (None, "null"):
        if not (zonemap.reachable(arm, *obj_xy)
                and zonemap.reachable(arm, *dest)):
            return False, None, None, (f"arm {arm} cannot reach both the object "
                                       f"and destination; a handover pad is needed")
        task.dest = dest          # decision valid: NOW the choice may persist
        if dest_from_basket:
            task.dest_by = "model"
        return True, dest, None, ""

    # handover route: arm must reach object + pad; some arm must finish from pad
    if pad not in C.EXCHANGE_PADS:
        return False, None, None, f"unknown pad {pad}"
    # NOTE: an UNNECESSARY pad route (the chosen arm could deliver directly)
    # is deliberately NOT rejected here. It is valid: safe, feasible, and
    # progressing. Vetoing it would censor the model's real decision quality
    # out of the makespan metric. It is logged as unnecessary_pad instead.
    # The same-pad check below is different in kind: a pad-to-same-pad leg
    # completes WITHOUT progress and can be re-proposed forever, so blocking
    # it is a liveness guarantee, not an efficiency preference.
    px, py = C.EXCHANGE_PADS[pad]["pos"]
    if math.hypot(obj_xy[0] - px, obj_xy[1] - py) < C.PAD_SKIP_RADIUS:
        return False, None, None, (f"the object is already at pad {pad}; "
                                   f"a handover through it would move nothing."
                                   f" Assign an arm that can deliver directly,"
                                   f" or wait (task_id -1) for one to free up")
    if not (zonemap.reachable(arm, *obj_xy) and zonemap.reachable(arm, px, py)):
        return False, None, None, f"arm {arm} cannot reach object and pad {pad}"
    # A disabled arm is frozen for the rest of the episode. Approving a
    # handover whose only possible finisher is dead strands the object on
    # the pad, so the second leg must come from an arm that can still move.
    finisher = [a for a in C.ARMS
                if not (a in coord.agents and coord.agents[a].arm.disabled)
                and C.can_grasp(a, task.obj)
                and zonemap.reachable(a, px, py)
                and zonemap.reachable(a, *dest)]
    if not finisher:
        return False, None, None, f"no arm can finish from pad {pad} to the destination"
    from core.control.tasks import Task
    sub = Task(obj=task.obj, dest=(px, py))
    sub.dest_by = "model"         # the model named this pad
    task.dest = dest              # decision valid: NOW the choice may persist
    if dest_from_basket:
        task.dest_by = "model"
    return True, (px, py), sub, ""


# ---------------------------------------------------------------------------
# The allocator.
# ---------------------------------------------------------------------------

class VLMAllocator:
    """Callable with the rule_based_allocate signature. Consults the model
    once per assignment round, caches the validated decision, and answers the
    coordinator's per-task loop consistently. Falls back to the rule."""

    def __init__(self, coord_ref, engine, condition="A", model_fn=openai_chat,
                 max_feedback=1, timeout=30.0, baskets=None,
                 fallback_resolver=None, audit_dir=None, enriched=True,
                 eligible=False):
        self.coord_ref = coord_ref          # set after Coordinator exists
        self.engine = engine
        self.condition = condition
        self.model_fn = model_fn
        self.max_feedback = max_feedback
        self.timeout = timeout
        self.baskets = baskets              # sorting scenes: name -> {pos}
        self.fallback_resolver = fallback_resolver  # task -> dest xy (oracle)
        self.enriched = enriched            # reach_ok_arms lists in the state
        # ABLATION: eligibility resolved for the model, not by it. Each task
        # carries eligible_arms (capability and reach together) and R3/R4
        # point at that list. Off by default, so baselines are unaffected.
        self.eligible = eligible
        # The version the model is ACTUALLY shown. Record THIS in meta, not
        # the module constant: a mismatch between the two is the drift that
        # already produced two false CHECK lines once.
        self.prompt_version = prompt_version(enriched, eligible)
        self.zonemap = None                 # set on the first __call__
        self.audit_dir = audit_dir          # per-consult prompt+frame trail
        self._audit_seq = 0                 # (None = auditing off)
        self._sig = None                    # (idle arms, ready task ids) at last consult
        self._cached = None                 # (task_id, arm, target, subtask)
        self.disabled = ()                  # set per call by the coordinator
        self._noop_since = None             # round token of the standing noop
        self.noop_watchdog = 240            # ticks; 0 disables the watchdog
        self.log = []                       # per-round outcome records
        self.stats = {"region_mismatches": 0,
                      "calls": 0, "valid_first": 0, "valid_after_feedback": 0,
                      "fallback": 0, "noop": 0, "errors": 0,
                      "rule_assigned": 0, "oracle_resolved": 0,
                      "unnecessary_pad": 0, "latency_ms_total": 0.0}

    def invalidate(self):
        """Drop the cached decision and force a re-consult next tick.

        Called by the coordinator when it DECLINES a decision it cannot
        execute yet, currently a handover onto an occupied pad. Without
        this the decision stays consumed and the re-consult signature
        stays unchanged, so the leg is never re-offered even once the pad
        clears."""
        self._cached = None
        self._sig = None
        self._noop_since = None
        self.stats["invalidated"] = self.stats.get("invalidated", 0) + 1

    def _consult(self, round_token):
        """Ask the model for one decision this round; validate with up to
        max_feedback corrective retries. Store the result (or None to signal
        fall-back-to-rule for this round)."""
        coord = self.coord_ref()
        state = build_state(coord, self.engine, tick=round_token,
                            baskets=self.baskets,
                            # enriched: hand the model the SAME reachability
                            # the validator enforces, so a reach rejection
                            # can only mean it ignored the list
                            zonemap=(self.zonemap if self.enriched else None),
                            eligible=self.eligible)
        image = None
        if self.condition == "V":
            image = grab_frame_b64(coord.cell.scene)
        messages = build_prompt(state, self.condition, image_b64=image)

        # Audit trail (verification workflow, 2026-07-25): the EXACT frame
        # sent to the API and the full initial prompt, one jsonl record per
        # consult. Joins the decision log on "round". Feedback re-prompts
        # are the fixed template plus the logged rejection reason, so the
        # initial record plus the decision log reconstructs every call.
        if self.audit_dir is not None:
            self._audit_seq += 1
            os.makedirs(self.audit_dir, exist_ok=True)
            img_file = None
            if image is not None:
                img_file = (f"consult_{self._audit_seq:03d}"
                            f"_round{round_token}.png")
                with open(os.path.join(self.audit_dir, img_file), "wb") as f:
                    f.write(base64.b64decode(image))
            sanitized = []
            for m in messages:
                c = m["content"]
                if isinstance(c, list):
                    c = [({"type": "image_file", "file": img_file}
                          if b.get("type") == "image_url" else b)
                         for b in c]
                sanitized.append({"role": m["role"], "content": c})
            # TRUNCATE on the first consult of an episode. Append mode
            # alone silently concatenated trails whenever a run reused an
            # --out-name, so consults.jsonl held 50 records for an episode
            # with 28 consults and every positional join in input_audit
            # read the wrong state. The episode JSON is overwritten on a
            # re-run; its audit trail must be too.
            mode = "w" if self._audit_seq == 1 else "a"
            with open(os.path.join(self.audit_dir, "consults.jsonl"),
                      mode) as f:
                f.write(json.dumps({"seq": self._audit_seq,
                                    "round": round_token,
                                    "condition": self.condition,
                                    "image_file": img_file,
                                    "messages": sanitized}) + "\n")

        reason = None
        latency_ms = 0.0                # summed over this round's attempts
        # Every rejected proposal, verbatim (2026-07-26): logging only the
        # rejection REASON hid WHAT was rejected, so a fallback could not be
        # attributed to a specific model choice. Attached to fallback and
        # valid_after_feedback entries.
        rejected = []
        for attempt in range(self.max_feedback + 1):
            if reason is not None:          # feedback re-prompt
                idle_now = [n for n, ag in coord.agents.items()
                            if ag.state == "IDLE" and not ag.arm.disabled]
                messages = messages + [
                    {"role": "assistant", "content": json.dumps(self._last_raw)},
                    {"role": "user",
                     "content": f"That choice was rejected: {reason}. "
                                f"Idle arms right now: "
                                f"{', '.join(idle_now) or 'none'}. "
                                f"Choose again, obeying the reach and grasp "
                                f"limits. If no valid assignment exists right "
                                f"now, answer with task_id -1 and arm null; "
                                f"waiting for a busy arm to free up is a "
                                f"legitimate choice."}]
            try:
                self.stats["calls"] += 1
                t0 = time.time()
                text = self.model_fn(messages, timeout=self.timeout)
                dt = (time.time() - t0) * 1000.0
                latency_ms += dt
                self.stats["latency_ms_total"] = round(
                    self.stats["latency_ms_total"] + dt, 1)
            except Exception as e:           # ANY model failure -> rule fallback
                dt = (time.time() - t0) * 1000.0
                latency_ms += dt
                self.stats["latency_ms_total"] = round(
                    self.stats["latency_ms_total"] + dt, 1)
                self.stats["errors"] += 1
                self.log.append({"round": round_token, "result": "error",
                                 "latency_ms": round(latency_ms, 1),
                                 "detail": f"{type(e).__name__}: {str(e)[:100]}"})
                self._cached = None
                return
            decision = parse_decision(text)
            self._last_raw = decision if decision is not None else {"raw": text[:80]}

            if is_noop(decision):
                self.stats["noop"] += 1
                # rejected[] on noops (schema v4): a noop reached on the
                # SECOND attempt was preceded by a refused proposal, and
                # dropping it hid 9 proposals per episode, inflating
                # first-pass validity and disguising corrected retreats
                # as proactive waiting.
                self.log.append({"round": round_token, "result": "noop",
                                 "latency_ms": round(latency_ms, 1),
                                 "rejected": rejected,
                                 "attempt": attempt + 1,
                                 "reason": (decision or {}).get("reason",
                                                                "")})
                self._cached = ("noop",)
                return

            ok, target, sub, why = validate_decision(decision, coord,
                                                      self.zonemap, self.baskets)
            if ok:
                task_obj = next((t for t in coord.pool
                                 if t.id == decision["task_id"]), None)
                key = "valid_first" if attempt == 0 else "valid_after_feedback"
                self.stats[key] += 1
                entry = {"round": round_token, "result": key,
                         "task_id": decision["task_id"],
                         "arm": decision["arm"],
                         "rejected": rejected,   # [] when valid_first
                         "arm_by": "model",
                         "dest_by": (task_obj.dest_by if task_obj
                                     is not None else None),
                         "via_pad": decision.get("via_pad"),
                         "latency_ms": round(latency_ms, 1),
                         "reason": decision.get("reason", "")}
                # Region-declaration quality (measured, never vetoed):
                # compare the model's declared zones with the true zones
                # its assignment occupies (object zone + actual target
                # zone, the pad when routed via one). A wrong or missing
                # declaration is stamped and counted, not rejected: the
                # physical locks own safety, and whether the model can
                # reason spatially about its own assignment is itself a
                # thesis measurement.
                from core.cell.locks import zone_of
                required = None
                if task_obj is not None and target is not None:
                    p = coord.cell.scene[task_obj.obj].data.root_pos_w[0]
                    required = sorted({zone_of(float(p[0]), float(p[1])),
                                       zone_of(target[0], target[1])})
                declared = decision.get("regions")
                if isinstance(declared, list):
                    declared = sorted({str(z).lower() for z in declared})
                else:
                    declared = None
                entry["regions_declared"] = declared
                entry["regions_required"] = required
                if required is not None:
                    entry["region_mismatch"] = declared != required
                    if declared != required:
                        self.stats["region_mismatches"] += 1
                # Efficiency is measured, never vetoed: a pad route the
                # chosen arm did not need is valid but wasteful; count it.
                if decision.get("via_pad") not in (None, "null") \
                        and task_obj is not None and task_obj.dest is not None:
                    p = coord.cell.scene[task_obj.obj].data.root_pos_w[0]
                    oxy = (float(p[0]), float(p[1]))
                    wasteful = (self.zonemap.reachable(decision["arm"], *oxy)
                                and self.zonemap.reachable(decision["arm"],
                                                           *task_obj.dest))
                    entry["unnecessary_pad"] = wasteful
                    if wasteful:
                        self.stats["unnecessary_pad"] += 1
                self.log.append(entry)
                self._cached = (decision["task_id"], decision["arm"], target, sub)
                return
            rejected.append({
                "attempt": attempt + 1,
                "task_id": (decision or {}).get("task_id"),
                "arm": (decision or {}).get("arm"),
                "via_pad": (decision or {}).get("via_pad"),
                # basket (schema v4): for a sorting task the model also
                # names the destination, and without it an offline audit
                # cannot tell WHICH delivery was refused. Two reach
                # rejections were mis-attributed for exactly this reason.
                "basket": (decision or {}).get("basket"),
                "model_reason": (decision or {}).get("reason", ""),
                "rejected_because": why,
                "unparseable": decision is None,
            })
            reason = why                     # loop for one feedback retry

        # exhausted retries -> rule fallback for this round
        self.stats["fallback"] += 1
        self.log.append({"round": round_token, "result": "fallback",
                         "latency_ms": round(latency_ms, 1),
                         "rejected": rejected,
                         "last_reason": reason})
        self._cached = None

    # ---- the rule_based_allocate-compatible entry point -------------------
    def __call__(self, task, obj_xy, idle_arms, zonemap, disabled=()):
        self.zonemap = zonemap
        self.disabled = disabled
        coord = self.coord_ref()
        # Consult the model only when the decision-relevant state has changed:
        # the set of idle arms and the set of ready (assignable) tasks. The
        # round token alone would consult every tick, and a lingering
        # idle-arm-plus-unassignable-task state then makes a synchronous
        # network call per physics step, which is the observed 'hang'. With
        # this gate, a stable state costs one call; any claim, completion,
        # requeue, or arm status change alters the signature and re-consults.
        done_ids = {t.id for t in coord.pool if t.done}
        ready = frozenset(
            t.id for t in coord.pool
            if not t.done and not t.failed and not t.claimed
            and (t.waiting_on is None or t.waiting_on in done_ids))
        idle = frozenset(n for n, ag in coord.agents.items()
                         if ag.state == "IDLE" and not ag.arm.disabled)
        sig = (idle, ready)
        # LIVENESS. The gate only re-consults when (idle arms, ready tasks)
        # changes. A noop changes neither, so if the model declines while
        # every arm is idle nothing will ever change again and the cell
        # sits until the tick limit with work still queued. Rather than
        # override the decision, which would veto an efficiency choice and
        # destroy the strategic-noop measurement, force a FRESH consult
        # once a noop has stood for noop_watchdog ticks.
        now = getattr(coord, "_assign_round", 0)
        stale_noop = False
        if self._cached == ("noop",) and self.noop_watchdog:
            if self._noop_since is None:
                self._noop_since = now
            elif now - self._noop_since >= self.noop_watchdog:
                stale_noop = True
        else:
            self._noop_since = None
        if sig != self._sig or stale_noop:
            self._sig = sig
            if stale_noop:
                self._noop_since = now
                self.stats["noop_watchdog_fired"] = \
                    self.stats.get("noop_watchdog_fired", 0) + 1
            self._consult(now)

        if self._cached is None:             # model failed/declined -> rule
            if task.dest is None and self.fallback_resolver is not None:
                task.dest = self.fallback_resolver(task)
                task.dest_by = "oracle"
                self.stats["oracle_resolved"] += 1
            arm, target, sub = rule_based_allocate(task, obj_xy, idle_arms,
                                                   zonemap, disabled)
            if sub is not None and task.dest is not None:
                # Patient floor. The greedy rule never waits: if only busy
                # arms can deliver directly, it invents a handover, which is
                # how the observed extra hop (pad_ne -> center -> basket)
                # arose after a model failure. As a SAFETY NET the rule may
                # only (a) assign direct legs, or (b) build a handover when
                # NO arm, idle or busy, could ever do the task directly.
                # Otherwise it offers nothing and the task waits for the
                # right arm. Same policy as the optimal allocator. The
                # standalone rule baseline keeps its greedy character.
                # Same reasoning inverted: a DEAD arm that could have
                # delivered directly must not suppress a handover that is
                # now genuinely required.
                direct_ever = any(
                    a not in disabled
                    and C.can_grasp(a, task.obj)
                    and zonemap.reachable(a, *obj_xy)
                    and zonemap.reachable(a, *task.dest)
                    for a in C.ARMS)
                if direct_ever:
                    return None, None, None
            if arm is not None:              # the rescue is never silent
                # ... but it must not be REPEATED either. While a handover
                # leg's pad is occupied, the coordinator re-runs allocation
                # every tick and lands here each time; one blocked episode
                # once produced 33 identical entries and inflated
                # rule_assigned from ~3 to 35, breaking the stats
                # arithmetic analyze.py depends on. Consecutive identical
                # rescues fold into ONE entry with a repeats counter; the
                # stat counts unique rescues.
                last = self.log[-1] if self.log else None
                if (last is not None
                        and last.get("result") == "rule_assigned"
                        and last.get("task_id") == task.id
                        and last.get("arm") == arm):
                    last["repeats"] = last.get("repeats", 1) + 1
                else:
                    self.stats["rule_assigned"] += 1
                    self.log.append({"round": getattr(coord,
                                                      "_assign_round", 0),
                                     "result": "rule_assigned",
                                     "task_id": task.id, "arm": arm,
                                     "arm_by": "rule",
                                     "dest_by": task.dest_by})
            return arm, target, sub
        if self._cached[0] in ("noop", "consumed"):   # nothing (more) this round
            return None, None, None

        tid, arm, target, sub = self._cached
        if task.id == tid and arm in idle_arms:
            # Consume with a sentinel, NOT None: None means 'model failed, use
            # the rule', and reusing it here let the rule silently allocate
            # every remaining task in the round with no log or fallback count.
            self._cached = ("consumed",)
            return arm, target, sub
        # the model's chosen task is not this one; offer nothing for others,
        # so the round yields exactly the model's single decision
        return None, None, None