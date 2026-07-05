"""Symbolic state extractor for the allocation layer.

Reads the live simulation and produces a clean, structured description of the scene
that the VLM task allocator plans over: the objects (position, mass, size), the arms
and their capabilities, and the named locations a plan can target.

The arms are HETEROGENEOUS and the allocator is meant to use that. Each arm exposes:
  - reach          how far it can reach (m)
  - payload        its STRENGTH: the heaviest object it can lift (kg)
  - grasp_max_size its GRASP VOLUME: the largest object its gripper can hold (m)
  - gripper_type   the kind of gripper
So a heavy or bulky object must go to a strong, wide-grip arm; a light small one can
go to either. Matching object mass/size to arm payload/grasp size is the allocation.

Parts of this file:
  1. THE CONTAINERS  (ObjectState, ArmState, LocationState, WorldState)
  2. THE BUILDER     (build_symbolic_state) - fills the containers from the live scene
  3. THE TRANSLATOR  (state_to_code, state_to_text) - turns the state into a prompt

Objects are labelled object_1, object_2, ... in a stable position-sorted order, and a
private label -> scene-key map is returned for the EXECUTION layer to act on.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


# ============================ PART 1: THE CONTAINERS ==========================
# Small labelled records defining the shape of what the allocator receives.

@dataclass(frozen=True)
class ObjectState:
    """Symbolic description of one object under a neutral label."""
    label: str                                   # neutral: object_1, object_2, ...
    position: Tuple[float, float, float]
    mass: float                                  # kg (objects differ; matched to payload)
    footprint: float                             # m (objects differ; matched to grasp size)


@dataclass(frozen=True)
class ArmState:
    """Symbolic description of one arm's fixed capabilities."""
    name: str
    base_position: Tuple[float, float, float]
    reach: float                                 # m: how far it can reach
    payload: float                               # kg: STRENGTH (heaviest liftable)
    grasp_max_size: float                        # m: GRASP VOLUME (widest graspable)
    gripper_type: str


@dataclass(frozen=True)
class LocationState:
    """A named place a plan can target, e.g. a relay point or a destination zone.

    Locations are purely symbolic (a name and a position), so they are safe to show
    the allocator. The model refers to them by name; execution resolves the name to
    real coordinates.
    """
    name: str
    position: Tuple[float, float, float]


@dataclass(frozen=True)
class WorldState:
    """The full symbolic state handed to the allocator (neutral labels only)."""
    objects: List[ObjectState]
    arms: List[ArmState]
    locations: List[LocationState]
    goal: str


# ============================ PART 3: THE BUILDER ============================
# Fills the containers from the live scene, runs the gate, keeps a private map.

def build_symbolic_state(scene, controllers, object_specs, goal, locations=None):
    """Read the live scene and return (WorldState, label_to_key).

    Args:
        scene: live InteractiveScene; objects are queried for current positions.
        controllers: iterable of arm controllers exposing capability attributes.
        object_specs: dict scene_key -> {"mass": float, "footprint": float}.
        goal: plain-language statement of what must be achieved.
        locations: optional dict name -> (x, y, z) of named places a plan may target
            (relay points, destination zones).

    Returns:
        world_state: the symbolic state the allocator sees (neutral object labels).
        label_to_key: private map neutral_label -> scene_key, for the EXECUTION layer
            to translate an allocation back onto real scene objects. Never shown to
            the allocator.

    Objects are labelled in a stable order (sorted by position), so
    the label is a function only of position, which the allocator already sees, and
    therefore carries no extra information.
    """
    # Read positions first so we can order objects geometrically (stable labels).
    keyed = []
    for key in object_specs:
        pos = tuple(float(v) for v in scene[key].data.root_pos_w[0])
        keyed.append((key, pos))
    keyed.sort(key=lambda kp: (round(kp[1][0], 3), round(kp[1][1], 3)))

    objects: List[ObjectState] = []
    label_to_key: Dict[str, str] = {}
    for i, (key, pos) in enumerate(keyed, start=1):
        label = f"object_{i}"
        spec = object_specs[key]
        obj = ObjectState(
            label=label,
            position=pos,
            mass=float(spec["mass"]),
            footprint=float(spec["footprint"]),
        )
        objects.append(obj)
        label_to_key[label] = key

    arms: List[ArmState] = []
    for c in controllers:
        base = tuple(float(v) for v in c.robot.data.root_pos_w[0])
        arms.append(ArmState(
            name=c.name,
            base_position=base,
            reach=float(c.REACH),
            payload=float(c.PAYLOAD),
            grasp_max_size=float(c.GRASP_MAX_SIZE),
            gripper_type=str(c.GRIPPER_TYPE),
        ))

    location_states: List[LocationState] = []
    for name, pos in (locations or {}).items():
        location_states.append(LocationState(name=name, position=tuple(float(v) for v in pos)))

    world = WorldState(objects=objects, arms=arms, locations=location_states, goal=goal)
    return world, label_to_key


# ============================ PART 4: THE TRANSLATOR =========================
# Turns the (already clean) state into a prompt for a text-LLM allocator. Two forms
# are provided. state_to_code is the DEFAULT, because prior work (SMART-LLM, Kannan
# et al., 2024) found that encoding robot skills and object properties as structured,
# code-like dictionaries improves an LLM's comprehension of the state versus loose
# prose. state_to_text is the readable form, kept so the two representations can be
# compared as an ablation. Both describe capabilities and tasks only.

def state_to_code(state: WorldState) -> str:
    """Serialise the symbolic state as a Python-style dict block (the default form).

    This mirrors the structured representation that prior LLM task-allocation work
    found easier for models to parse. Neutral labels only; capability-based, structured text.
    It is the exact text the allocator receives.
    """
    lines = [f'goal = "{state.goal}"', "", "robots = {"]
    for a in state.arms:
        b = a.base_position
        lines.append(
            f'    "{a.name}": {{"base": ({b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}), '
            f'"reach": {a.reach:.2f}, "payload": {a.payload:.1f}, '
            f'"grasp_max_size": {a.grasp_max_size:.2f}, "gripper": "{a.gripper_type}"}},'
        )
    lines.append("}")
    lines.append("")
    lines.append("objects = {")
    for o in state.objects:
        p = o.position
        lines.append(
            f'    "{o.label}": {{"position": ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}), '
            f'"mass": {o.mass:.2f}, "footprint": {o.footprint:.2f}}},'
        )
    lines.append("}")
    lines.append("")
    lines.append("locations = {")
    for loc in state.locations:
        p = loc.position
        lines.append(f'    "{loc.name}": ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}),')
    lines.append("}")
    return "\n".join(lines)


def state_to_text(state: WorldState) -> str:
    """Serialise the symbolic state as readable prose (alternative to state_to_code).

    Kept for a representation ablation (structured vs prose). Symbolic capability facts only.
    """
    lines = [f"GOAL: {state.goal}", "", "ARMS:"]
    for a in state.arms:
        lines.append(
            f"  - {a.name}: base=({a.base_position[0]:.2f}, {a.base_position[1]:.2f}, "
            f"{a.base_position[2]:.2f}), reach={a.reach:.2f} m, payload={a.payload:.1f} kg, "
            f"grasp_max_size={a.grasp_max_size:.2f} m, gripper={a.gripper_type}"
        )
    lines.append("")
    lines.append("OBJECTS:")
    for o in state.objects:
        lines.append(
            f"  - {o.label}: position=({o.position[0]:.2f}, {o.position[1]:.2f}, "
            f"{o.position[2]:.2f}), mass={o.mass:.2f} kg, footprint={o.footprint:.2f} m"
        )
    lines.append("")
    lines.append("LOCATIONS:")
    for loc in state.locations:
        lines.append(
            f"  - {loc.name}: position=({loc.position[0]:.2f}, "
            f"{loc.position[1]:.2f}, {loc.position[2]:.2f})"
        )
    return "\n".join(lines)


# ============================ STANDALONE EXAMPLE =============================
# Run this file directly (`python state.py`) to see the extractor work WITHOUT
# Isaac Lab. It uses tiny fakes that mimic only the bits of the scene and the arm
# controllers that the extractor actually reads (object/arm positions and the arm
# capability attributes), so you can watch the inputs turn into the allocator's
# view, the private map, and the capability match.

if __name__ == "__main__":

    # --- Minimal fakes standing in for the live Isaac Lab objects ---
    class _FakeData:
        def __init__(self, pos):
            self.root_pos_w = [pos]            # extractor reads root_pos_w[0]

    class _FakeEntity:
        def __init__(self, pos):
            self.data = _FakeData(pos)

    class _FakeScene:
        def __init__(self, entities):
            self._e = entities
        def __getitem__(self, key):
            return self._e[key]

    class _FakeArm:
        def __init__(self, name, base, reach, payload, grasp_max_size, gripper_type):
            self.name = name
            self.robot = _FakeEntity(base)     # extractor reads robot.data.root_pos_w
            self.REACH = reach
            self.PAYLOAD = payload
            self.GRASP_MAX_SIZE = grasp_max_size
            self.GRIPPER_TYPE = gripper_type

    # A scene with two objects on opposite sides of the table.
    scene = _FakeScene({
        "small_block": _FakeEntity([0.0, -0.22, 0.775]),
        "big_block":   _FakeEntity([0.0,  0.22, 0.775]),
    })
    # Two heterogeneous arms with real-ish capability specs.
    controllers = [
        _FakeArm("franka", [-0.55, 0.0, 0.75], 0.855, 3.0, 0.08, "parallel_jaw"),
        _FakeArm("ur",     [ 0.75, 0.0, 0.75], 1.30, 12.5, 0.14, "adaptive_2f"),
    ]
    # The two objects DIFFER in weight and size, so capability matters: the big/heavy
    # block needs the stronger, wider-grip UR; the small light one fits either arm.
    object_specs = {
        "small_block": {"mass": 0.20, "footprint": 0.05},
        "big_block":   {"mass": 8.00, "footprint": 0.12},
    }
    goal = "Move both objects to their drop zones."
    # Named places a plan may target: a relay point in the middle (both arms reach it)
    # and a destination zone on each side.
    locations = {
        "relay":  (0.0, 0.0, 0.78),
        "zone_a": (-0.35, -0.22, 0.78),
        "zone_b": (0.35, 0.22, 0.78),
    }

    # --- Build the symbolic state and show what each consumer gets ---
    world, label_to_key = build_symbolic_state(
        scene, controllers, object_specs, goal, locations
    )

    print("=" * 70)
    print("1) WHAT THE ALLOCATOR SEES (default: structured code-like form):")
    print("=" * 70)
    print(state_to_code(world))

    print()
    print("-" * 70)
    print("   (alternative readable form, kept for a representation ablation):")
    print("-" * 70)
    print(state_to_text(world))

    print()
    print("=" * 70)
    print("2) PRIVATE MAP (execution-only; the allocator never sees this):")
    print("=" * 70)
    print("   ", label_to_key)
    print("   -> e.g. if the allocator assigns 'object_2', execution acts on",
          repr(label_to_key["object_2"]))

    # --- Show the capability match the allocator is meant to reason about ---
    print()
    print("=" * 70)
    print("3) CAPABILITY MATCH (which arm can handle which object):")
    print("=" * 70)
    for o in world.objects:
        ok = [a.name for a in world.arms
              if o.mass <= a.payload and o.footprint <= a.grasp_max_size]
        print(f"   {o.label} (mass={o.mass:.2f} kg, size={o.footprint:.2f} m) "
              f"-> arms that can handle it: {ok}")