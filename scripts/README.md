# Multi-Robot VLM Task Allocation — code

Four robotic arms on a table (two UR10e, two Franka Panda), one per edge, driven by a
vision-language model (Qwen) that plans pick-and-place / relay tasks. The model reads a
symbolic state (and, in the VLM condition, a top-down image), produces a plan, the plan 
is checked, and the arms execute it.

## Folder layout (flat code, no packaging)

    scene.py          THE scene. Run this. Describes the world (table, four arms,
                      objects, top-down camera) and runs the tasks. Has run MODES.
    controllers.py    Arm control: the shared IK + kinematic-grasp logic, and the
                      Franka/UR subclasses. One source of truth for how an arm moves.
    state.py          Pure Python: builds the symbolic state the model sees (neutral 
                      object labels, arms, locations; cue-leak gate).
    planner.py        Pure Python: asks Qwen for a plan (text, or text + image) and
                      checks it (real names, no dependency loops, every move reachable).
    baselines.py      Parked rule-based allocator (not wired in).
    test_qwen.py      Standalone check that the planner can reach the Qwen endpoint.
    README.md
    docs/
      ARCHITECTURE.md
      LITERATURE_POSITIONING.md
    archive/          Retired files kept for reference (the old two-arm scene, etc.).

Keep `scene.py`, `controllers.py`, `state.py`, `planner.py`, and `baselines.py` in the
SAME folder so they import each other by plain name. `scene.py` imports `controllers`
AFTER the Omniverse app launches (controllers imports Isaac Lab modules at import time).

## Running

The environment (Isaac Lab 2.3.0 launchable; UR uses the Robotiq 2F-140 via a fallback
import) and the Qwen endpoint are set outside the code. For the model, set three env vars:

    export QWEN_ENDPOINT="https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
    export QWEN_MODEL="qwen-vl-max"
    export QWEN_API_KEY="sk-..."

Confirm the endpoint answers first:

    python3 test_qwen.py

Then run the scene. Pick a mode by setting `MODE` near the bottom of `scene.py`:

    "camera"  save one top-down frame to captures/ (proves the camera works)
    "probe"   ask Qwen to DESCRIBE what it sees (proves the model reads the image)
    "motion"  move each arm in and back (apparatus check)
    "relay"   FLOOR condition: Qwen plans from TEXT only, then execute
    "vlm"     VLM condition: Qwen plans from TEXT + a top-down image, then execute

    python3 scene.py            # windowed (falls back to headless on the launchable)
    python3 scene.py --headless # no GUI

The camera renders offscreen (enable_cameras is forced on), so it works even though the
interactive GLFW window cannot open on the headless launchable.

## The floor vs VLM comparison

`relay` and `vlm` send the SAME model the SAME symbolic text; the only difference is
whether a top-down image is attached. So the variable is modality, not model. This is
the core of the measurement: what visual grounding adds to allocation.

Known open item: the fragility cue (a look-alike "glass" object) is not yet visually
distinguishable to the model at the current top-down view — the probe reports both
objects as light blue. Making the cue visible to the model is required before the VLM
condition can show any advantage over the floor.