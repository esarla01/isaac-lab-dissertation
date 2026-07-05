"""Arm controllers: shared IK + kinematic-grasp logic for one robot arm.

This is the EXECUTION-CONTROL layer, factored out of the scene so there is ONE source
of truth for how an arm moves and grasps. The scene file describes the world and the
task; this file describes how any single arm is driven.

  ArmController      shared differential-IK control and kinematic-grasp logic
  FrankaController   Franka Panda specifics (parallel gripper, capability specs)
  URController       UR10e specifics (Robotiq driver joint, ready stance)

Two design choices explain most of the non-obvious code:

* IK runs through Isaac Lab's DifferentialIKController. PhysX returns the Jacobian in
  the WORLD frame while the IK command is in the robot BASE frame; they must agree, so
  the Jacobian is rotated into the base frame before use (see _jacobian_b). This is a
  no-op for an unrotated base and essential for a yawed base.

* Grasping is KINEMATIC: on grasp the object is locked to the hand and follows it
  rigidly until release (attach / detach / _update_carried). Execution is held
  constant and reliable rather than tuned against contact physics.

NOTE: this module imports Isaac Lab modules at import time, so it must only be
imported AFTER the Omniverse app is launched (the scene file does exactly that).
"""

import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import (
    subtract_frame_transforms,
    combine_frame_transforms,
    matrix_from_quat,
    quat_inv,
)

# --- Motion parameters internal to arm control (used by the reach/grip primitives). ---
GRASP_QUAT_W = (0.0, 1.0, 0.0, 0.0)  # top-down grasp: hand z aligned with world -z
REACH_TOL = 0.015                    # arrival tolerance for a reach (m)
REACH_MAX_STEPS = 900                # cap on reach iterations (UR converges slower)
GRIP_STEPS = 120                     # steps held while the gripper opens/closes


class ArmController:
    """Shared differential-IK control and kinematic-grasp logic for one arm."""

    GRIP_OPEN = None
    GRIP_CLOSE = None
    TOOL_OFFSET = None
    HOME_ARM_POSE = None

    def __init__(self, name, scene, sim, arm_joint_expr, ee_body_name):
        self.name = name
        self.scene = scene
        self.sim = sim
        self.robot = scene[name]
        self.device = sim.device
        self.sim_dt = sim.get_physics_dt()

        cfg = SceneEntityCfg(name, joint_names=arm_joint_expr, body_names=[ee_body_name])
        cfg.resolve(scene)
        self.arm_ids = cfg.joint_ids
        self.ee_body = cfg.body_ids[0]
        self.ee_jac = self.ee_body - 1 if self.robot.is_fixed_base else self.ee_body

        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls"
        )
        self.ik = DifferentialIKController(ik_cfg, num_envs=1, device=self.device)

        self._carried = None
        self._carry_off_pos = None
        self._carry_off_quat = None

        print(f"[DIAG] {name}: arm_ids={self.arm_ids} ee_body={self.ee_body} "
              f"jac={self.ee_jac} fixed_base={self.robot.is_fixed_base}")

    # --- Hooks used during settling (overridden by the UR) ---
    def prepare(self):
        """Called once before settling. Default: nothing (Franka needs no prep)."""
        pass

    def apply_rest_target(self):
        """Command the arm to hold its rest pose for one settle step."""
        self.robot.set_joint_position_target(self.robot.data.default_joint_pos)

    # --- Gripper ---
    def set_gripper(self, val):
        raise NotImplementedError

    # --- Kinematics helpers ---
    def _ee_pose_b(self):
        ee_w = self.robot.data.body_state_w[:, self.ee_body, 0:7]
        root_w = self.robot.data.root_state_w[:, 0:7]
        return subtract_frame_transforms(
            root_w[:, 0:3], root_w[:, 3:7], ee_w[:, 0:3], ee_w[:, 3:7]
        )

    def _jacobian_b(self):
        """EE Jacobian rotated from world frame into the base frame (handles any yaw)."""
        jac_w = self.robot.root_physx_view.get_jacobians()[:, self.ee_jac, :, self.arm_ids]
        root_rot = matrix_from_quat(quat_inv(self.robot.data.root_quat_w))
        jac_b = jac_w.clone()
        jac_b[:, 0:3, :] = torch.bmm(root_rot, jac_b[:, 0:3, :])
        jac_b[:, 3:6, :] = torch.bmm(root_rot, jac_b[:, 3:6, :])
        return jac_b

    # --- Single control step ---
    def reach_step(self, goal_pos_w, goal_quat_w, grip, render):
        root_w = self.robot.data.root_state_w[:, 0:7]
        gp = torch.tensor([goal_pos_w], device=self.device, dtype=torch.float32)
        gq = torch.tensor([goal_quat_w], device=self.device, dtype=torch.float32)
        pos_b_cmd, quat_b_cmd = subtract_frame_transforms(root_w[:, 0:3], root_w[:, 3:7], gp, gq)
        self.ik.set_command(torch.cat([pos_b_cmd, quat_b_cmd], dim=-1))

        pos_b, quat_b = self._ee_pose_b()
        jac_b = self._jacobian_b()
        joint_des = self.ik.compute(pos_b, quat_b, jac_b, self.robot.data.joint_pos[:, self.arm_ids])
        self.robot.set_joint_position_target(joint_des, joint_ids=self.arm_ids)
        self.set_gripper(grip)

        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.sim_dt)
        self._update_carried()

        ee_w = self.robot.data.body_state_w[0, self.ee_body, 0:3]
        return torch.norm(ee_w - gp[0]).item()

    # --- Motion primitives ---
    def move_to(self, xy, z, grip, label):
        err, reached = 99.0, False
        for s in range(REACH_MAX_STEPS):
            err = self.reach_step((xy[0], xy[1], z), GRASP_QUAT_W, grip, render=(s % 2 == 0))
            if err < REACH_TOL:
                reached = True
                break
        print(f"[{'OK' if reached else '..'}] {self.name} {label}: err={err:.4f}")

    def grip_hold(self, xy, z, grip, label):
        for _ in range(GRIP_STEPS):
            self.reach_step((xy[0], xy[1], z), GRASP_QUAT_W, grip, render=True)
        state = "open" if grip > self.GRIP_CLOSE else "closed"
        print(f"[OK] {self.name} {label} (gripper -> {state})")

    def go_home(self, steps=150, render=True):
        if self.HOME_ARM_POSE is None:
            home = self.robot.data.default_joint_pos[:, self.arm_ids]
        else:
            home = torch.tensor([self.HOME_ARM_POSE], device=self.device, dtype=torch.float32)
        for _ in range(steps):
            self.robot.set_joint_position_target(home, joint_ids=self.arm_ids)
            self.set_gripper(self.GRIP_OPEN)
            self.scene.write_data_to_sim()
            self.sim.step(render=render)
            self.scene.update(self.sim_dt)

    def grasp_z(self, obj_center_z):
        return obj_center_z + self.TOOL_OFFSET

    # --- Kinematic grasp ---
    def attach(self, obj):
        self._carried = obj
        hand = self.robot.data.body_state_w[:, self.ee_body, 0:7]
        self._carry_off_pos = torch.tensor(
            [[0.0, 0.0, self.TOOL_OFFSET]], device=self.device, dtype=torch.float32
        )
        self._carry_off_quat = quat_inv(hand[:, 3:7])
        self._set_gravity(obj, disabled=True)

    def detach(self):
        if self._carried is not None:
            self._set_gravity(self._carried, disabled=False)
        self._carried = None

    def _update_carried(self):
        if self._carried is None:
            return
        hand = self.robot.data.body_state_w[:, self.ee_body, 0:7]
        new_pos, new_quat = combine_frame_transforms(
            hand[:, 0:3], hand[:, 3:7], self._carry_off_pos, self._carry_off_quat
        )
        self._carried.write_root_pose_to_sim(torch.cat([new_pos, new_quat], dim=-1))
        self._carried.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))

    @staticmethod
    def _set_gravity(obj, disabled):
        flags = obj.root_physx_view.get_disable_gravities()
        flags[:] = 1 if disabled else 0
        obj.root_physx_view.set_disable_gravities(flags, torch.arange(flags.shape[0]))


class FrankaController(ArmController):
    """Franka Panda with a parallel two-finger gripper. Takes a NAME so two can exist."""
    GRIP_OPEN = 0.04
    GRIP_CLOSE = 0.0
    TOOL_OFFSET = 0.107
    # --- Capability specs (heterogeneous: the allocator matches tasks to these). ---
    REACH = 0.855            # max reach radius (m), Franka Panda spec
    PAYLOAD = 3.0            # STRENGTH: rated payload (kg) - the lighter arm
    GRASP_MAX_SIZE = 0.08    # GRASP VOLUME: widest object the parallel jaw can hold (m)
    GRIPPER_TYPE = "parallel_jaw"

    def __init__(self, name, scene, sim):
        super().__init__(name, scene, sim, ["panda_joint.*"], "panda_hand")
        self.finger_ids = [
            next(i for i, n in enumerate(self.robot.joint_names) if n == "panda_finger_joint1"),
            next(i for i, n in enumerate(self.robot.joint_names) if n == "panda_finger_joint2"),
        ]
        print(f"[DIAG] {name} finger_ids={self.finger_ids}")

    def set_gripper(self, val):
        self.robot.set_joint_position_target(
            torch.full((1, 2), val, device=self.device), joint_ids=self.finger_ids
        )


class URController(ArmController):
    """UR10e with a single Robotiq driver joint. Takes a NAME so two can exist."""
    GRIP_OPEN = 0.0
    GRIP_CLOSE = 0.85
    TOOL_OFFSET = 0.18
    # --- Capability specs (heterogeneous: the allocator matches tasks to these). ---
    REACH = 1.30             # max reach radius (m), UR10e spec
    PAYLOAD = 12.5           # STRENGTH: rated payload (kg) - the stronger arm
    GRASP_MAX_SIZE = 0.14    # GRASP VOLUME: widest object the 2F gripper can hold (m)
    GRIPPER_TYPE = "adaptive_2f"
    READY_POSE = (0.0, -1.57, 1.57, -1.57, -1.57, 0.0)
    HOME_ARM_POSE = READY_POSE

    def __init__(self, name, scene, sim):
        super().__init__(
            name, scene, sim,
            ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
            "wrist_3_link",
        )
        self.finger_ids = [
            next(i for i, n in enumerate(self.robot.joint_names) if n == "finger_joint")
        ]
        print(f"[DIAG] {name} finger_ids={self.finger_ids}")

    def prepare(self):
        """Seat the arm in its ready stance before settling."""
        self.set_ready_pose()

    def apply_rest_target(self):
        """Hold the ready-stance arm joints during settling."""
        self.robot.set_joint_position_target(
            self.robot.data.joint_pos[:, self.arm_ids], joint_ids=self.arm_ids
        )

    def set_ready_pose(self):
        q = self.robot.data.joint_pos.clone()
        ready = torch.tensor(self.READY_POSE, device=self.device, dtype=q.dtype)
        for col, jid in enumerate(self.arm_ids):
            q[0, jid] = ready[col]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q[:, self.arm_ids], joint_ids=self.arm_ids)

    def set_gripper(self, val):
        self.robot.set_joint_position_target(
            torch.full((1, 1), val, device=self.device), joint_ids=self.finger_ids
        )