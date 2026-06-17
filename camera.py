"""
camera.py — Simulated overhead camera for the PyBullet scene.

Provides:
  • capture()         → returns (rgb, depth) numpy arrays
  • pixel_to_world()  → back-projects a 2D pixel to a 3D world point
  • visualise()       → shows the captured frame with OpenCV (debug)
"""

import pybullet as p
import numpy as np
import cv2
from config import *


class Camera:
    """
    Top-down perspective camera attached to the PyBullet scene.
    Uses a fixed view matrix (no physical camera body in simulation).
    """

    def __init__(self):
        self.width   = IMG_WIDTH
        self.height  = IMG_HEIGHT
        self._build_matrices()

    # ─────────────────────────────────────── matrix setup ────────────────────

    def _build_matrices(self):
        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAM_TARGET,
            distance=CAM_DISTANCE,
            yaw=CAM_YAW,
            pitch=CAM_PITCH,
            roll=CAM_ROLL,
            upAxisIndex=2
        )

        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=CAM_FOV,
            aspect=self.width / self.height,
            nearVal=CAM_NEAR,
            farVal=CAM_FAR
        )

        # IMPORTANT: reshape with column-major order
        self._view_np = np.array(self.view_matrix).reshape(4, 4, order='F')
        self._proj_np = np.array(self.proj_matrix).reshape(4, 4, order='F')

        # Correct OpenGL order
        self._vp_inv = np.linalg.inv(self._proj_np @ self._view_np)

    # ─────────────────────────────────────── capture ─────────────────────────

    def capture(self):
        """
        Render one frame.
        Returns
        -------
        rgb   : (H, W, 3) uint8  — RGB image
        depth : (H, W)    float  — metric depth in metres
        """
        _, _, px, depth_buf, _ = p.getCameraImage(
            width            = self.width,
            height           = self.height,
            viewMatrix       = self.view_matrix,
            projectionMatrix = self.proj_matrix,
            renderer         = p.ER_TINY_RENDERER
        )

        # px is RGBA uint8
        rgba  = np.array(px, dtype=np.uint8).reshape(self.height, self.width, 4)
        rgb   = rgba[:, :, :3]

        # Convert PyBullet normalised depth [0,1] → metric depth
        depth_raw = np.array(depth_buf, dtype=np.float32).reshape(self.height, self.width)
        depth     = CAM_FAR * CAM_NEAR / (CAM_FAR - (CAM_FAR - CAM_NEAR) * depth_raw)

        return rgb, depth

    # ─────────────────────────────────────── back-projection ─────────────────

    def pixel_to_world(self, u: int, v: int, world_z: float = None):
        """
        Back-project image pixel (u, v) to a 3D world coordinate.

        If world_z is given (known table height), the function intersects
        the camera ray with the horizontal plane z = world_z.
        Otherwise it uses depth from the last capture (pass depth array).

        Parameters
        ----------
        u, v     : pixel column, row
        world_z  : known Z of the target plane in world coordinates

        Returns
        -------
        world_point : np.ndarray shape (3,)
        """
        # Normalised device coordinates (NDC)
        ndc_x =  (2.0 * u / self.width  - 1.0)
        ndc_y = -(2.0 * v / self.height - 1.0)   # flip Y

        # Two points on the ray (near and far planes) in clip space
        near_clip = np.array([ndc_x, ndc_y, -1.0, 1.0])
        far_clip  = np.array([ndc_x, ndc_y,  1.0, 1.0])

        # Unproject to world space
        near_w = self._vp_inv @ near_clip
        far_w  = self._vp_inv @ far_clip
        near_w /= near_w[3]
        far_w  /= far_w[3]

        ray_origin = near_w[:3]
        ray_dir    = far_w[:3] - near_w[:3]

        if world_z is None:
            world_z = TABLE_HEIGHT + BOX_HALF_EXT[2]   # default: box top surface

        # Intersect ray with horizontal plane z = world_z
        if abs(ray_dir[2]) < 1e-8:
            return ray_origin  # ray nearly horizontal — return origin

        t = (world_z - ray_origin[2]) / ray_dir[2]
        world_point = ray_origin + t * ray_dir
        return world_point[:3]

    # ─────────────────────────────────────── debug visualisation ─────────────

    def visualise(self, rgb: np.ndarray, detections=None, window: str = "Camera"):
        """
        Display the RGB frame with optional detection overlays.

        detections : list of dicts with keys 'bbox', 'label', 'centroid'
        """
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if detections:
            for det in detections:
                x, y, w, h = det['bbox']
                colour_bgr = (0, 0, 200) if det['label'] == 'red' else (200, 0, 0)
                cv2.rectangle(vis, (x, y), (x + w, y + h), colour_bgr, 2)
                cx, cy = det['centroid']
                cv2.circle(vis, (int(cx), int(cy)), 4, colour_bgr, -1)
                cv2.putText(vis, det['label'], (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour_bgr, 1)
        cv2.imshow(window, vis)
        cv2.waitKey(1)
        return vis