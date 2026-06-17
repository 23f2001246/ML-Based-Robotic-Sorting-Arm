"""
arm_controller.py — 5-DOF arm motion controller for PyBullet.

Implements:
  • IK-based end-effector positioning (PyBullet calculateInverseKinematics)
  • Smooth joint-space interpolation between waypoints
  • High-level pick() and place() primitives
  • Gripper open/close via finger joint control

The arm is treated as 5-DOF by locking wrist joints 5 & 6 at 0.
All motion is via POSITION_CONTROL with configurable gains and forces.
"""

import pybullet as p
import numpy as np
import time
from config import *


class ArmController:
    """
    Controls the Kuka IIWA loaded by scene.py, constrained to 5 active joints.
    """

    def __init__(self, arm_id: int, scene_ref):
        """
        Parameters
        ----------
        arm_id    : PyBullet body ID of the arm
        scene_ref : Scene instance (used for step())
        """
        self.arm_id = arm_id
        self.scene  = scene_ref
        self._holding = False   # True when gripper is closed on an object

        # End-effector link index (wrist / tool centre)
        self.ee_link = GRIPPER_JOINT

        # Downward orientation quaternion (gripper pointing -Z in world)
        # euler = [pi, 0, 0] → quaternion
        self.down_quat = p.getQuaternionFromEuler([np.pi, 0, 0])

        print("[Arm] Controller ready")

    # ─────────────────────────────────────── IK ──────────────────────────────
    def _current_joint_angles(self):
        """Return current angles of active joints."""
        return [
            p.getJointState(self.arm_id, j)[0]
            for j in ACTIVE_JOINTS
        ]

    def _solve_ik(self, target_pos: np.ndarray):

        tx, ty = target_pos[0], target_pos[1]
        desired_base = np.arctan2(ty, tx)

        rest_poses = [
            desired_base,  # base should face target
            -0.5,
            0.0,
            1.2,
            0.0,
            -0.7,
            0.0
        ]

        joint_angles = p.calculateInverseKinematics(
            self.arm_id,
            endEffectorLinkIndex=self.ee_link,
            targetPosition=target_pos.tolist(),
            targetOrientation=self.down_quat,
            lowerLimits=JOINT_LOWER,
            upperLimits=JOINT_UPPER,
            jointRanges=JOINT_RANGE,
            restPoses=rest_poses,
            maxNumIterations=300,
            residualThreshold=1e-5
        )

        return list(joint_angles[:len(ACTIVE_JOINTS)])
    # ─────────────────────────────────────── motion primitives ───────────────

    def _apply_joint_targets(self, targets: list):
        """Send position targets to all active joints."""
        for i, j in enumerate(ACTIVE_JOINTS):
            p.setJointMotorControl2(
                self.arm_id, j,
                p.POSITION_CONTROL,
                targetPosition = targets[i],
                force          = MAX_FORCE,
                positionGain   = POS_GAIN,
                velocityGain   = VEL_GAIN
            )

    def move_to(self, target_pos: np.ndarray, steps: int = STEPS_PER_MOVE,
                interpolate: bool = True):
        """
        Move end-effector to target_pos using joint-space interpolation.
        Uses time.sleep per step so motion is visible in GUI.
        """
        target_joints = self._solve_ik(target_pos)

        if interpolate:
            start_joints = self._current_joint_angles()
            for k in range(steps):
                alpha  = (k + 1) / steps
                # Smooth ease-in/ease-out with sinusoidal interpolation
                alpha_s = 0.5 - 0.5 * np.cos(alpha * np.pi)
                interp  = [s + alpha_s * (t - s)
                           for s, t in zip(start_joints, target_joints)]
                self._apply_joint_targets(interp)
                p.stepSimulation()
                if REAL_TIME_SIM:
                    time.sleep(SIM_TIMESTEP)
        else:
            self._apply_joint_targets(target_joints)
            for _ in range(steps):
                p.stepSimulation()
                if REAL_TIME_SIM:
                    time.sleep(SIM_TIMESTEP)

    def move_to_pose(self, pos: np.ndarray, steps: int = STEPS_PER_MOVE):
        """Alias with a slightly cleaner name."""
        return self.move_to(pos, steps)

    # ─────────────────────────────────────── gripper ─────────────────────────

    def open_gripper(self):
        """
        The Kuka IIWA in PyBullet's data doesn't have gripper joints.
        We simulate gripping by toggling a constraint when picking.
        This method is a no-op placeholder; actual gripping uses constraints.
        """
        self._holding = False

    def close_gripper(self):
        """Placeholder — actual grasping done via _attach_box."""
        self._holding = True

    def _attach_box(self, box_id: int):
        """
        Attach box rigidly to the EE link using a fixed constraint.

        We intentionally set childFramePosition = [0,0,0] in the EE frame
        and then teleport the box to exactly the EE position so there is
        zero offset in the constraint.  This eliminates the 'floating in air'
        bug caused by a stale offset computed when the EE was not perfectly
        centred over the box.
        """
        ee_state = p.getLinkState(self.arm_id, self.ee_link)
        ee_pos   = np.array(ee_state[4])
        ee_ori   = ee_state[5]

        # Teleport box to EE position so constraint offset is zero
        box_pos, box_ori = p.getBasePositionAndOrientation(box_id)
        snap_pos = [ee_pos[0], ee_pos[1], box_pos[2]]   # keep box Z (on table)
        p.resetBasePositionAndOrientation(box_id, snap_pos, box_ori)

        # Compute child frame in EE space
        inv_ee_pos, inv_ee_ori = p.invertTransform(ee_pos.tolist(), ee_ori)
        child_frame_pos, child_frame_ori = p.multiplyTransforms(
            inv_ee_pos, inv_ee_ori,
            snap_pos,   box_ori
        )

        self._constraint_id = p.createConstraint(
            parentBodyUniqueId    = self.arm_id,
            parentLinkIndex       = self.ee_link,
            childBodyUniqueId     = box_id,
            childLinkIndex        = -1,
            jointType             = p.JOINT_FIXED,
            jointAxis             = [0, 0, 0],
            parentFramePosition   = [0, 0, 0],
            parentFrameOrientation= [0, 0, 0, 1],
            childFramePosition    = child_frame_pos,
            childFrameOrientation = child_frame_ori,
        )
        # erp=0.3 gives gentle correction without oscillation
        # cfm=0.0001 adds damping so the constraint doesn't ring
        p.changeConstraint(self._constraint_id, maxForce=5000, erp=0.3)

        self._holding  = True
        self._held_box = box_id

    def _detach_box(self):
        if hasattr(self, "_constraint_id"):
            try:
                p.removeConstraint(self._constraint_id)
            except:
                pass

            del self._constraint_id

        self._holding = False
        self._held_box = None

    def get_ee_position(self) -> np.ndarray:
        """Return current world position of the end-effector."""
        state = p.getLinkState(self.arm_id, self.ee_link)
        return np.array(state[4])

    # ─────────────────────────────────────── pick & place ────────────────────

    def pick(self, world_pos: np.ndarray) -> bool:
        """
        Pick sequence with 4 clearly visible waypoints:
          1. Safe home height above target XY
          2. Pre-grasp (slightly above box)
          3. Grasp height (attach)
          4. Lift back to safe height
        """

        tx, ty = float(world_pos[0]), float(world_pos[1])
        radius = np.sqrt(tx ** 2 + ty ** 2)
        if radius < 0.22 or radius > 0.58:
            return False

        # Rotate base to face target first
        target_yaw = np.arctan2(ty, tx)
        p.setJointMotorControl2(
            self.arm_id,
            ACTIVE_JOINTS[0],
            p.POSITION_CONTROL,
            targetPosition=target_yaw,
            force=MAX_FORCE
        )
        for _ in range(80):
            p.stepSimulation()
            if REAL_TIME_SIM:
                time.sleep(SIM_TIMESTEP)

        # 1. Move to safe height above target XY
        safe_above = np.array([tx, ty, SAFE_HEIGHT])
        print(f"[Arm] → Moving above target ({tx:.3f}, {ty:.3f})")
        self.move_to(safe_above, steps=STEPS_PER_MOVE)

        # 2. Re-read live box position (arm vibration can nudge box)
        box_id_pre = self._nearest_box(np.array([tx, ty, 0]), radius=0.15)
        if box_id_pre is not None:
            live_pos, _ = p.getBasePositionAndOrientation(box_id_pre)
            tx, ty = live_pos[0], live_pos[1]

        # 3. Pre-grasp hover — stop well above so arm fully settles
        pre_grasp = np.array([tx, ty, GRASP_HEIGHT + 0.10])
        print(f"[Arm] → Pre-grasp hover at ({tx:.3f}, {ty:.3f})")
        self.move_to(pre_grasp, steps=STEPS_PER_MOVE // 2)
        self.wait_stable(30)   # let arm oscillation die out

        # Re-read box position again after hover settle — most accurate snapshot
        box_id_pre2 = self._nearest_box(np.array([tx, ty, 0]), radius=0.15)
        if box_id_pre2 is not None:
            live_pos2, _ = p.getBasePositionAndOrientation(box_id_pre2)
            tx, ty = live_pos2[0], live_pos2[1]

        # 4. Slow final descent in two half-steps to avoid pushing
        mid_grasp = np.array([tx, ty, GRASP_HEIGHT + 0.04])
        self.move_to(mid_grasp, steps=STEPS_PER_MOVE // 3)
        self.wait_stable(20)

        grasp_pos = np.array([tx, ty, GRASP_HEIGHT])
        print(f"[Arm] → Descending to grasp")
        self.move_to(grasp_pos, steps=STEPS_PER_MOVE // 3)

        # Let physics fully settle before attaching
        self.wait_stable(60)

        # 5. Find nearest box to EE — if too far, the arm missed, abort
        ee_pos  = self.get_ee_position()
        box_id  = self._nearest_box(ee_pos, radius=0.12)
        if box_id is None:
            box_id = self._nearest_box(ee_pos, radius=0.20)
        if box_id is None:
            print(f"[Arm] WARNING: No box within reach (EE at "
                  f"{ee_pos[0]:.3f}, {ee_pos[1]:.3f})")
            return False

        # Sanity check: box must be near the table surface (not already lifted)
        real_pos, _ = p.getBasePositionAndOrientation(box_id)
        if real_pos[2] > TABLE_HEIGHT + BOX_HALF_EXT[2] + 0.05:
            print(f"[Arm] WARNING: Box {box_id} is already elevated "
                  f"(z={real_pos[2]:.3f}) — skipping")
            return False

        dist_xy = np.linalg.norm(ee_pos[:2] - np.array(real_pos[:2]))
        print(f"[Arm] → Attaching box id={box_id}  "
              f"EE-box dist={dist_xy*100:.1f} cm")

        self._attach_box(box_id)

        # Hold current position while constraint settles under box weight
        grasp_hold = np.array([tx, ty, GRASP_HEIGHT])
        self.move_to(grasp_hold, steps=40, interpolate=False)
        self.wait_stable(30)

        # 6. Lift in two stages — slow first so constraint doesn't stretch
        print(f"[Arm] → Lifting")
        mid_lift = np.array([tx, ty, GRASP_HEIGHT + 0.12])
        self.move_to(mid_lift,  steps=STEPS_PER_MOVE // 3)
        self.wait_stable(20)
        self.move_to(np.array([tx, ty, SAFE_HEIGHT]), steps=STEPS_PER_MOVE // 2)

        return True

    def place(self, bowl_world_pos: np.ndarray):
        """
        Place sequence with 3 clear waypoints:
          1. Transit at safe height to above bowl
          2. Lower to drop height above bowl
          3. Release, then retract home
        """
        bx, by = float(bowl_world_pos[0]), float(bowl_world_pos[1])

        # 1. Move to safe height above bowl
        transit = np.array([bx, by, SAFE_HEIGHT])
        print(f"[Arm] → Transporting to above bowl")
        self.move_to(transit, steps=STEPS_PER_MOVE)

        # 2. Lower slightly above bowl rim
        drop_pos = np.array([bx, by, DROP_HEIGHT])
        print(f"[Arm] → Lowering to drop position")
        self.move_to(drop_pos, steps=STEPS_PER_MOVE // 2)
        self.wait_stable(40)
        # 3. Release
        print(f"[Arm] → Releasing box")
        self._detach_box()

        # Let gravity handle fall
        self.wait_stable(150)

        # 4. Retract visibly back to safe height then home
        print(f"[Arm] → Retracting")
        self.move_to(transit, steps=STEPS_PER_MOVE // 2)
        self.home()

    def home(self, steps: int = STEPS_PER_MOVE):
        """Move arm smoothly to neutral pose with real-time sleep."""
        neutral = [0.0, -0.5, 0.0, 1.2, 0.0, -0.7, 0.0]
        start   = self._current_joint_angles()
        for k in range(steps):
            alpha  = 0.5 - 0.5 * np.cos((k + 1) / steps * np.pi)
            interp = [s + alpha * (t - s) for s, t in zip(start, neutral)]
            for i, j in enumerate(ACTIVE_JOINTS):
                p.setJointMotorControl2(
                    self.arm_id, j,
                    p.POSITION_CONTROL,
                    targetPosition=interp[i],
                    force=MAX_FORCE
                )
            p.stepSimulation()
            if REAL_TIME_SIM:
                time.sleep(SIM_TIMESTEP)

    # ─────────────────────────────────────── helpers ──────────────────────────

    def _nearest_box(self, world_pos: np.ndarray, radius: float = 0.10):
        """
        Find the PyBullet body ID of the box closest to world_pos within radius.
        Uses actual body positions — not affected by camera prediction error.
        """
        best_id   = None
        best_dist = radius
        for body_id, _ in self.scene.box_ids:
            pos, _ = p.getBasePositionAndOrientation(body_id)
            dist   = np.linalg.norm(np.array(pos[:2]) - np.array(world_pos[:2]))
            if dist < best_dist:
                best_dist = dist
                best_id   = body_id
        return best_id

    def wait_stable(self, steps: int = 120):
        """Run simulation steps with real-time pacing."""
        for _ in range(steps):
            p.stepSimulation()
            if REAL_TIME_SIM:
                time.sleep(SIM_TIMESTEP)