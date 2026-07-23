"""Layer 3: state builder and prompt construction.

Turns the live cell into the inputs the MLLM allocator will receive. Two
experiment conditions are supported:

  A (structured): a ground-truth JSON state of arms, objects, tasks, locks,
    and recent events. Tests reasoning with perfect perception.
  B (visual): the overhead camera frame plus a minimal JSON (arm capabilities
    and task list only; no object positions). Tests perception-grounded
    reasoning; the model must read the scene from pixels.

No LLM calls happen here. Layer 4 consumes build_state / build_prompt and
adds the model behind the allocator interface.
"""

import base64
import io
import json
import math

import numpy as np

from core.cell import cell_config as C
from core.cell.locks import zone_of


# ---------------------------------------------------------------------------
# State assembly (ground truth, condition A).
# ---------------------------------------------------------------------------

def pad_at(x, y):
    """Name of the exchange pad at (x, y), or None. Stated explicitly in
    the object state because deriving it requires matching coordinates
    across the JSON, which the model demonstrably fails at (it repeatedly
    re-proposed handovers for objects already sitting on the pad)."""
    for pad, spec in C.EXCHANGE_PADS.items():
        px, py = spec["pos"]
        if math.hypot(x - px, y - py) < C.PAD_SKIP_RADIUS:
            return pad
    return None

def build_state(coord, engine, tick, baskets=None):
    """Full ground-truth cell state as a JSON-ready dict."""
    scene = coord.cell.scene
    arms = []
    for name, agent in coord.agents.items():
        arm = agent.arm
        ee = arm.ee_pos_w()[0]
        arms.append({
            "name": name,
            "type": C.ARMS[name]["type"],
            "base_xy": [round(v, 2) for v in C.ARMS[name]["pos"][:2]],
            "reach_m": C.ARM_TYPES[C.ARMS[name]["type"]]["reach"],
            "max_grasp_m": C.ARM_TYPES[C.ARMS[name]["type"]]["max_grasp_m"],
            "payload_kg": C.ARM_TYPES[C.ARMS[name]["type"]]["payload_kg"],
            "delicate_ok": C.ARM_TYPES[C.ARMS[name]["type"]]["delicate_ok"],
            "state": agent.state,
            "disabled": arm.disabled,
            "holding": arm._carried[0] if arm._carried else None,
            "ee_xy": [round(float(ee[0]), 2), round(float(ee[1]), 2)],
        })

    objects = []
    carried = {a._carried[0]: n for n, a in coord.cell.arms.items()
               if a._carried is not None}
    for obj_name in engine.active:
        p = scene[obj_name].data.root_pos_w[0]
        spec = C.OBJECT_SPECS.get(obj_name, C.OBJECT_SPECS["_default"])
        if "category" in spec:               # YCB: semantic category
            cat = spec["category"]
        else:                                # legacy cube pool: colour by
            idx = int(obj_name.split("_")[-1])   # creation index
            cat = C.OBJECT_CATEGORIES[idx % len(C.OBJECT_CATEGORIES)]
        objects.append({
            "name": obj_name,
            "category": cat,
            "xy": [round(float(p[0]), 2), round(float(p[1]), 2)],
            "zone": zone_of(float(p[0]), float(p[1])),
            "at_pad": pad_at(float(p[0]), float(p[1])),
            "grasp_m": spec["grasp_m"],
            "mass_kg": spec["mass_kg"],
            "delicate": spec.get("delicate", False),
            "carried_by": carried.get(obj_name),
        })

    def task_status(t):
        if t.failed:
            return "failed"
        if t.done:
            return "done"
        if t.claimed:
            return "in_progress"
        if t.waiting_on is not None:
            return "waiting_on_" + str(t.waiting_on)
        return "queued"

    # Only actionable tasks are shown to the allocator. Completed and failed
    # tasks are hidden (they invite reasoning about already-handled work);
    # their count is summarised instead. Handover parent/child both appear
    # only while still active.
    actionable = [t for t in coord.pool if not t.done and not t.failed]
    tasks = [{
        "id": t.id, "object": t.obj,
        "dest_xy": ([round(v, 2) for v in t.dest] if t.dest is not None else None),
        "dest_zone": (zone_of(*t.dest) if t.dest is not None else "unassigned"),
        "status": task_status(t), "attempts": t.attempts,
    } for t in actionable]
    completed_count = sum(1 for t in coord.pool if t.done)
    failed_count = sum(1 for t in coord.pool if t.failed)

    events = [{"t": round(e.t, 1), "kind": e.kind,
               "params": {k: (round(v, 2) if isinstance(v, float) else v)
                          for k, v in e.params.items()}}
              for e in engine.applied_log[-6:]]

    return {
        "tick": tick,
        "table": {"size_xy": list(C.TABLE_TOP[:2]),
                  "zones": ["center"] + ["nw", "ne", "sw", "se"],
                  "center_radius": C.CENTER_RADIUS},
        "exchange_pads": {k: {"xy": list(v["pos"]), "arms": list(v["arms"])}
                          for k, v in C.EXCHANGE_PADS.items()},
        "arms": arms,
        "objects": objects,
        "tasks": tasks,
        "baskets": ({name: {"xy": list(spec["pos"])}
                     for name, spec in baskets.items()} if baskets else None),
        "tasks_completed": completed_count,
        "tasks_failed": failed_count,
        "zone_locks": dict(coord.locks.holder),
        "zone_inbound": {z: list(q) for z, q in
                         getattr(coord.locks, "reservations", {}).items()
                         if q},
        "recent_events": events,
        "metrics": {"blocked_ticks": dict(coord.m.blocked),
                    "requeued": coord.m.requeued},
    }


# ---------------------------------------------------------------------------
# Camera frame (condition B).
# ---------------------------------------------------------------------------

def grab_frame_b64(scene, camera="table_cam"):
    """Current overhead RGB frame as base64 PNG (for the vision model)."""
    rgb = scene[camera].data.output["rgb"][0].detach().cpu().numpy()[..., :3]
    if rgb.dtype != np.uint8:
        rgb = ((rgb * 255).clip(0, 255) if rgb.max() <= 1.0
               else rgb.clip(0, 255)).astype(np.uint8)
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Prompt construction.
# ---------------------------------------------------------------------------

# Bumped on ANY wording change to the prompts below or the feedback
# re-prompt in vlm_allocator. Recorded in every episode JSON so runs are
# attributable to an exact prompt. Freeze this before experiments.
PROMPT_VERSION = "2026-07-20a"   # zone occupancy in state; "regions" declaration in the answer

SYSTEM_PROMPT = """You are the task allocator for a four-arm robotic cell.

The cell: a {tx} x {ty} m table, world origin at its centre, x east, y north.
Two UR10 arms (reach 1.30 m, grasp up to 0.14 m and 10 kg) sit mid-table on
the west and east edges. Two Franka arms (reach 0.855 m, grasp up to 0.08 m
and 3 kg) sit on the south and north edges. All face inward. Objects must be
transported to destinations. An arm can only do a task if BOTH the object
and the destination are within its reach, AND the object fits within its
grasp size and payload limits; large or heavy objects are UR-only. If no single
arm can, route via an exchange pad reachable from both sides and answer with
the pad leg. Use a pad ONLY when no single arm can reach both the object and
the destination; never propose a pad for an arm that can deliver directly.
An object whose "at_pad" field names a pad has ALREADY completed
its handover leg and is waiting on that pad: never route it via any pad
again; assign an arm that can deliver it directly to the destination, or
wait (task_id -1) until one is idle. Objects marked "delicate" require a
force-controlled grasp: only arms with "delicate_ok" true may handle them,
including every leg of a handover. Zones (center disc r={cr} m plus quadrants nw/ne/sw/se) are
mutually exclusive workspaces; prefer allocations that avoid making arms
queue for the same zone. The state shows each zone's occupancy:
"zone_locks" lists current holders and "zone_inbound" lists arms already
assigned work heading into a zone. In every assignment answer, ALSO
declare the zones your chosen assignment will occupy as "regions": the
zone containing the object and the zone containing its target (the pad if
you answer via_pad, otherwise the destination). A zone is the center disc
if the point is within r={cr} m of the origin, else the quadrant named by
the point's signs (x>=0,y>=0 is ne; x>=0,y<0 is se; x<0,y>=0 is nw;
x<0,y<0 is sw). Disabled arms cannot move and their bodies block
the space where they froze. Tasks marked in_progress or waiting are already
being handled: never reassign them. Choose only among queued tasks for an
idle arm. If no queued task can be assigned to any idle arm right now,
answer with task_id -1 and arm null.

SORTING TASKS: a task whose dest_xy is null has no destination yet. YOU
choose it: pick the basket where this object belongs so that objects of the
same kind end up together (the state lists "baskets" with their positions;
match the object's colour or type to the right basket). For such a task,
include "basket": "<basket name>" in your reply. The chosen arm must be able
to reach both the object and that basket.

Answer ONLY with JSON, no prose:
{{"task_id": <int>, "arm": "<arm name>", "via_pad": "<pad name or null>",
  "basket": "<basket name, or null if the task already has a destination>",
  "regions": ["<zone>", "<zone>"],
  "reason": "<one short sentence>"}}
For a noop (task_id -1) omit "regions" or use []."""


def system_prompt():
    return SYSTEM_PROMPT.format(tx=C.TABLE_TOP[0], ty=C.TABLE_TOP[1],
                                cr=C.CENTER_RADIUS)


def build_prompt(state, condition, image_b64=None):
    """Messages list (OpenAI chat format) for condition 'A' or 'B'."""
    # The arm states are already in the JSON, but restating the idle set in
    # the instruction line makes it salient: observed first-attempt errors
    # were overwhelmingly picks of busy arms whose busy status was present
    # in the state yet under-attended (same rationale as EMOS's resumes).
    idle = [a["name"] for a in state["arms"]
            if a["state"] == "IDLE" and not a["disabled"]]
    ask = ("\nIdle arms right now: " + (", ".join(idle) or "none") +
           ".\nAllocate the most urgent QUEUED task to ONE of these idle "
           "arms, or answer task_id -1 if none can be assigned now.")
    if condition == "A":
        user_text = "Cell state:\n" + json.dumps(state, indent=1) + ask
        content = [{"type": "text", "text": user_text}]
    else:
        minimal = {
            "arms": [{k: a[k] for k in ("name", "type", "base_xy", "reach_m",
                                        "state", "disabled")}
                     for a in state["arms"]],
            "tasks": state["tasks"],
            "exchange_pads": state["exchange_pads"],
            "recent_events": state["recent_events"],
        }
        user_text = ("The image is the overhead view of the table "
                     "(top of image is north/+y, right is east/+x). "
                     "Object positions must be read from the image.\n"
                     "Known state:\n" + json.dumps(minimal, indent=1) + ask)
        content = [
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": user_text},
        ]
    return [{"role": "system", "content": system_prompt()},
            {"role": "user", "content": content}]


def parse_decision(text):
    """Extract the decision JSON from a model reply. Returns dict or None."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        d = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if "task_id" in d and "arm" in d:
        d.setdefault("via_pad", None)
        d.setdefault("regions", None)
        return d
    return None


def is_noop(decision):
    """True if the model declined to allocate (nothing assignable now)."""
    return decision is not None and decision.get("task_id") == -1