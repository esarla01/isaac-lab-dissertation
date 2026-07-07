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

import json
import os
import time
import urllib.request
import urllib.error

import cell_config as C
from state_builder import (build_state, build_prompt, grab_frame_b64,
                           parse_decision, is_noop)
from tasks import rule_based_allocate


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

def validate_decision(decision, coord, zonemap):
    """Return (ok, target, subtask, reason). Mirrors what the rule guarantees
    structurally, so a valid model choice and a rule choice are interchangeable.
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
    pad = decision.get("via_pad")
    if pad in (None, "null"):
        if not (zonemap.reachable(arm, *obj_xy)
                and zonemap.reachable(arm, *task.dest)):
            return False, None, None, (f"arm {arm} cannot reach both the object "
                                       f"and destination; a handover pad is needed")
        return True, task.dest, None, ""

    # handover route: arm must reach object + pad; some arm must finish from pad
    if pad not in C.EXCHANGE_PADS:
        return False, None, None, f"unknown pad {pad}"
    px, py = C.EXCHANGE_PADS[pad]["pos"]
    if not (zonemap.reachable(arm, *obj_xy) and zonemap.reachable(arm, px, py)):
        return False, None, None, f"arm {arm} cannot reach object and pad {pad}"
    finisher = [a for a in C.ARMS if C.can_grasp(a, task.obj)
                and zonemap.reachable(a, px, py)
                and zonemap.reachable(a, *task.dest)]
    if not finisher:
        return False, None, None, f"no arm can finish from pad {pad} to the destination"
    from tasks import Task
    sub = Task(obj=task.obj, dest=(px, py))
    return True, (px, py), sub, ""


# ---------------------------------------------------------------------------
# The allocator.
# ---------------------------------------------------------------------------

class VLMAllocator:
    """Callable with the rule_based_allocate signature. Consults the model
    once per assignment round, caches the validated decision, and answers the
    coordinator's per-task loop consistently. Falls back to the rule."""

    def __init__(self, coord_ref, engine, condition="A", model_fn=openai_chat,
                 max_feedback=1, timeout=30.0):
        self.coord_ref = coord_ref          # set after Coordinator exists
        self.engine = engine
        self.condition = condition
        self.model_fn = model_fn
        self.max_feedback = max_feedback
        self.timeout = timeout
        self._round = None                  # token identifying the current round
        self._cached = None                 # (task_id, arm, target, subtask)
        self.log = []                       # per-round outcome records
        self.stats = {"calls": 0, "valid_first": 0, "valid_after_feedback": 0,
                      "fallback": 0, "noop": 0, "errors": 0}

    def _consult(self, round_token):
        """Ask the model for one decision this round; validate with up to
        max_feedback corrective retries. Store the result (or None to signal
        fall-back-to-rule for this round)."""
        coord = self.coord_ref()
        state = build_state(coord, self.engine, tick=round_token)
        image = None
        if self.condition == "B":
            image = grab_frame_b64(coord.cell.scene)
        messages = build_prompt(state, self.condition, image_b64=image)

        reason = None
        for attempt in range(self.max_feedback + 1):
            if reason is not None:          # feedback re-prompt
                messages = messages + [
                    {"role": "assistant", "content": json.dumps(self._last_raw)},
                    {"role": "user",
                     "content": f"That choice was rejected: {reason}. "
                                f"Choose again, obeying the reach and grasp limits."}]
            try:
                self.stats["calls"] += 1
                text = self.model_fn(messages, timeout=self.timeout)
            except Exception as e:           # ANY model failure -> rule fallback
                self.stats["errors"] += 1
                self.log.append({"round": round_token, "result": "error",
                                 "detail": f"{type(e).__name__}: {str(e)[:100]}"})
                self._cached = None
                return
            decision = parse_decision(text)
            self._last_raw = decision if decision is not None else {"raw": text[:80]}

            if is_noop(decision):
                self.stats["noop"] += 1
                self.log.append({"round": round_token, "result": "noop"})
                self._cached = ("noop",)
                return

            ok, target, sub, why = validate_decision(decision, coord, self.zonemap)
            if ok:
                key = "valid_first" if attempt == 0 else "valid_after_feedback"
                self.stats[key] += 1
                self.log.append({"round": round_token, "result": key,
                                 "task_id": decision["task_id"],
                                 "arm": decision["arm"],
                                 "via_pad": decision.get("via_pad"),
                                 "reason": decision.get("reason", "")})
                self._cached = (decision["task_id"], decision["arm"], target, sub)
                return
            reason = why                     # loop for one feedback retry

        # exhausted retries -> rule fallback for this round
        self.stats["fallback"] += 1
        self.log.append({"round": round_token, "result": "fallback",
                         "last_reason": reason})
        self._cached = None

    # ---- the rule_based_allocate-compatible entry point -------------------
    def __call__(self, task, obj_xy, idle_arms, zonemap):
        self.zonemap = zonemap
        coord = self.coord_ref()
        # A new round is any tick where the cached decision has been consumed
        # or the round token changed. The coordinator bumps _assign_round each
        # tick; we consult once per round, lazily, on the first task it offers.
        token = getattr(coord, "_assign_round", 0)
        if token != self._round:
            self._round = token
            self._consult(token)

        if self._cached is None:             # model failed/declined -> rule
            return rule_based_allocate(task, obj_xy, idle_arms, zonemap)
        if self._cached[0] == "noop":        # model says nothing to assign
            return None, None, None

        tid, arm, target, sub = self._cached
        if task.id == tid and arm in idle_arms:
            self._cached = None              # consume: one assignment per round
            return arm, target, sub
        # the model's chosen task is not this one; offer nothing for others,
        # so the round yields exactly the model's single decision
        return None, None, None
