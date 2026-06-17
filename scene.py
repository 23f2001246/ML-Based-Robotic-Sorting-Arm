"""
scene.py — PyBullet scene with fully randomised box AND bowl positions.

Changes vs original
-------------------
• _create_bowls() draws random positions from BOWL_SPAWN_* config bounds
  instead of using fixed RED_BOWL_POS / BLUE_BOWL_POS.
• Bowl body IDs are tracked so the scene can expose their live positions.
• get_bowl_centre() reads the live bowl position (works after randomisation).
• randomise_bowls() can be called to re-roll bowls mid-episode if needed.
"""

import pybullet as p
import pybullet_data
import numpy as np
import random
import math
import time
from config import *


class Scene:

    def __init__(self, gui: bool = True):
        self.gui = gui
        self.physics_client = None
        self.arm_id         = None
        self.table_id       = None
        self.box_ids        = []          # list of (body_id, label)
        self._bowl_body_ids = {}          # 'red'/'blue' → list of PyBullet body IDs
        self._bowl_positions = {}         # 'red'/'blue' → [x, y, z]
        self._connect()
        self._load_scene()

    # ─────────────────────────────── connection ──────────────────────────────

    def _connect(self):
        mode = p.GUI if self.gui else p.DIRECT
        self.physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, GRAVITY)
        p.setTimeStep(SIM_TIMESTEP)

        if self.gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=CAM_DISTANCE,
                cameraYaw=45,
                cameraPitch=-35,
                cameraTargetPosition=CAM_TARGET
            )
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

    # ─────────────────────────────── scene loading ───────────────────────────

    def _load_scene(self):
        p.loadURDF("plane.urdf")
        self._create_table()
        self._load_arm()
        self._create_bowls()
        self._create_boxes()

    # ─────────────────────────────── TABLE ───────────────────────────────────

    def _create_table(self):
        col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXT)
        vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXT,
                                        rgbaColor=TABLE_RGBA)
        tabletop_z = TABLE_HEIGHT - TABLE_HALF_EXT[2]
        self.table_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_shape,
            baseVisualShapeIndex=vis_shape,
            basePosition=[0, 0, tabletop_z]
        )
        # Very high friction on table side — box-on-table product = 1.0 * 50 = 50 (grippy)
        # Box-on-box product = 1.0 * 1.0 = 1.0 (slippery, no sticking)
        p.changeDynamics(
            self.table_id, -1,
            lateralFriction=50.0,
            spinningFriction=20.0,
            restitution=0.0,
        )
        # Legs
        leg_height    = TABLE_HEIGHT - TABLE_HALF_EXT[2]
        leg_thickness = 0.03
        leg_col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[leg_thickness, leg_thickness, leg_height / 2]
        )
        leg_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[leg_thickness, leg_thickness, leg_height / 2],
            rgbaColor=[0.4, 0.25, 0.1, 1]
        )
        ox, oy = TABLE_HALF_EXT[0] - 0.05, TABLE_HALF_EXT[1] - 0.05
        for lx, ly in [(ox, oy), (-ox, oy), (ox, -oy), (-ox, -oy)]:
            p.createMultiBody(0, leg_col, leg_vis,
                              [lx, ly, leg_height / 2])

    # ─────────────────────────────── ARM ─────────────────────────────────────

    def _load_arm(self):
        corrected_base_ori = p.getQuaternionFromEuler([0, 0, np.pi])
        self.arm_id = p.loadURDF(
            ARM_URDF,
            basePosition=ARM_BASE_POS,
            baseOrientation=corrected_base_ori,
            useFixedBase=True
        )
        num_joints = p.getNumJoints(self.arm_id)
        print(f"[Scene] Arm loaded — {num_joints} joints total")
        for j in range(num_joints):
            info = p.getJointInfo(self.arm_id, j)
            print(f"  joint {j}: {info[1].decode()} | type={info[2]}")

        for locked_j in [5, 6]:
            p.setJointMotorControl2(
                self.arm_id, locked_j,
                p.POSITION_CONTROL,
                targetPosition=0.0,
                force=MAX_FORCE
            )
        neutral = [0.0, -0.5, 0.0, 1.0, 0.0, 0.5, 0.0]
        for i, j in enumerate(ACTIVE_JOINTS):
            p.resetJointState(self.arm_id, j, neutral[i])

    # ─────────────────────────────── BOWLS ───────────────────────────────────

    @staticmethod
    def _random_bowl_pos(r_min, r_max, a_min, a_max):
        r = random.uniform(r_min, r_max)
        a = random.uniform(a_min, a_max)
        return [r * math.cos(a), r * math.sin(a), TABLE_HEIGHT + 0.001]

    def _build_bowl(self, position, rgba,
                    radius=BOWL_RADIUS, height=BOWL_HEIGHT):
        """
        Construct a square bowl (base + 4 walls) and return all body IDs.
        """
        ids = []
        wall_t = 0.02
        base_t = 0.02

        base_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[radius, radius, base_t / 2])
        base_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[radius, radius, base_t / 2],
            rgbaColor=rgba)
        ids.append(p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=base_col,
            baseVisualShapeIndex=base_vis,
            basePosition=[position[0], position[1], position[2]]
        ))

        wh = height
        # X-walls
        wx_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[wall_t / 2, radius, wh / 2])
        wx_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[wall_t / 2, radius, wh / 2],
            rgbaColor=rgba)
        for sign in (+1, -1):
            ids.append(p.createMultiBody(
                0, wx_col, wx_vis,
                [position[0] + sign * radius,
                 position[1],
                 position[2] + wh / 2]
            ))
        # Y-walls
        wy_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[radius, wall_t / 2, wh / 2])
        wy_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[radius, wall_t / 2, wh / 2],
            rgbaColor=rgba)
        for sign in (+1, -1):
            ids.append(p.createMultiBody(
                0, wy_col, wy_vis,
                [position[0],
                 position[1] + sign * radius,
                 position[2] + wh / 2]
            ))
        return ids

    def _create_bowls(self):
        """Randomise bowl positions and build them."""
        self._bowl_body_ids  = {}
        self._bowl_positions = {}

        red_pos  = self._random_bowl_pos(
            BOWL_SPAWN_RMIN, BOWL_SPAWN_RMAX,
            BOWL_RED_AMIN,   BOWL_RED_AMAX)
        blue_pos = self._random_bowl_pos(
            BOWL_SPAWN_RMIN, BOWL_SPAWN_RMAX,
            BOWL_BLUE_AMIN,  BOWL_BLUE_AMAX)

        self._bowl_positions['red']  = red_pos
        self._bowl_positions['blue'] = blue_pos

        self._bowl_body_ids['red']  = self._build_bowl(red_pos,  RED_BOWL_RGBA)
        self._bowl_body_ids['blue'] = self._build_bowl(blue_pos, BLUE_BOWL_RGBA)

        print(f"[Scene] Red  bowl at ({red_pos[0]:.3f}, {red_pos[1]:.3f})")
        print(f"[Scene] Blue bowl at ({blue_pos[0]:.3f}, {blue_pos[1]:.3f})")

    def _remove_bowls(self):
        for colour, ids in self._bowl_body_ids.items():
            for bid in ids:
                try:
                    p.removeBody(bid)
                except Exception:
                    pass
        self._bowl_body_ids  = {}
        self._bowl_positions = {}

    def randomise_bowls(self):
        """Remove existing bowls and place new ones at fresh random positions."""
        self._remove_bowls()
        self._create_bowls()

    # ─────────────────────────────── BOXES ───────────────────────────────────

    def _create_boxes(self):
        self.box_ids = []
        occupied = []

        def random_pos():
            for _ in range(200):
                r = random.uniform(BOX_SPAWN_RMIN, BOX_SPAWN_RMAX)
                a = random.uniform(BOX_SPAWN_AMIN, BOX_SPAWN_AMAX)
                x = r * math.cos(a)
                y = r * math.sin(a)

                too_close = False
                # Keep away from both bowls
                for colour in ('red', 'blue'):
                    bp = self._bowl_positions.get(colour, RED_BOWL_POS)
                    if math.hypot(x - bp[0], y - bp[1]) < BOWL_RADIUS + 0.12:
                        too_close = True
                        break
                for ox, oy in occupied:
                    if math.hypot(x - ox, y - oy) < 0.08:
                        too_close = True
                        break
                if not too_close:
                    occupied.append((x, y))
                    return x, y
            raise RuntimeError("Could not find valid box position")

        colours = (
            [('red',  RED_RGBA)]  * N_RED_BOXES +
            [('blue', BLUE_RGBA)] * N_BLUE_BOXES
        )
        random.shuffle(colours)

        for label, rgba in colours:
            x, y = random_pos()
            z = TABLE_HEIGHT + BOX_HALF_EXT[2]

            col_shape = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=BOX_HALF_EXT)
            vis_shape = p.createVisualShape(
                p.GEOM_BOX, halfExtents=BOX_HALF_EXT, rgbaColor=rgba)
            body_id = p.createMultiBody(
                baseMass=BOX_MASS,
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=vis_shape,
                basePosition=[x, y, z]
            )
            # High friction + damping so boxes stay put and do not bounce
            # lateralFriction=1.0 keeps box-on-box contacts slippery (1*1=1)
            # while box-on-table is still grippy (1*50=50 from table side)
            p.changeDynamics(
                body_id, -1,
                lateralFriction=1.0,
                spinningFriction=0.01,
                rollingFriction=0.001,
                restitution=0.0,
                linearDamping=0.9,
                angularDamping=0.9,
            )
            self.box_ids.append((body_id, label))
            print(f"  [Scene] {label} box id={body_id} at ({x:.3f}, {y:.3f})")

        print(f"[Scene] {len(self.box_ids)} boxes created")

    # ─────────────────────────────── helpers ─────────────────────────────────

    def get_bowl_centre(self, colour: str) -> np.ndarray:
        """Return the live world position of the named bowl + drop offset."""
        pos = self._bowl_positions.get(colour)
        if pos is None:
            # Fallback to defaults if scene not yet initialised
            pos = RED_BOWL_POS if colour == 'red' else BLUE_BOWL_POS
        return np.array(pos) + np.array([0, 0, 0.08])

    def get_bowl_position(self, colour: str) -> list:
        """Return raw [x, y, z] of bowl base."""
        return self._bowl_positions.get(
            colour,
            RED_BOWL_POS if colour == 'red' else BLUE_BOWL_POS
        )

    def step(self, n: int = 1):
        for _ in range(n):
            p.stepSimulation()
            if self.gui and REAL_TIME_SIM:
                time.sleep(SIM_TIMESTEP)

    def disconnect(self):
        p.disconnect(self.physics_client)