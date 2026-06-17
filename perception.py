"""
perception.py — Detects and localises coloured boxes using ML coordinate prediction.

Changes vs original
--------------------
• pixel_to_world() ray-casting replaced by CoordPredictor.predict_ensemble()
  — the ML model predicts (x, y) world coords directly from (u, v) pixels.
• CoordPredictor is passed in at construction time (trained externally).
• Camera back-projection is kept as an optional fallback if predictor is None.

Pipeline per frame
------------------
1. Capture RGB image via Camera
2. Convert to HSV, threshold for red & blue regions
3. Find contours; filter by area; compute bounding boxes & centroids
4. Back-project centroid pixel → (x, y) via CoordPredictor (ML)
5. Classify ROI patch with ColourClassifier (CNN)
6. Fuse pixel vote + CNN classification
7. Return list of Detection objects
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from config import *


@dataclass
class Detection:
    label:       str
    confidence:  float
    centroid_px: Tuple[int, int]
    world_pos:   np.ndarray
    bbox:        Tuple[int, int, int, int]
    roi:         np.ndarray = field(repr=False)


class Perception:
    """
    Wraps Camera + ColourClassifier + CoordPredictor to produce Detection
    objects each frame.
    """

    def __init__(self, camera, classifier, coord_predictor=None):
        """
        Parameters
        ----------
        camera           : camera.Camera instance
        classifier       : classifier.ColourClassifier (trained)
        coord_predictor  : coord_predictor.CoordPredictor (trained) or None
                           — if None, falls back to Camera.pixel_to_world()
        """
        self.camera          = camera
        self.classifier      = classifier
        self.coord_predictor = coord_predictor

    # ─────────────────────────────────────── public API ──────────────────────

    def detect(self, world_z: float = None) -> List[Detection]:
        """
        Capture a frame and return all detected coloured boxes.
        """
        rgb, depth = self.camera.capture()
        bgr        = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if world_z is None:
            world_z = TABLE_HEIGHT + BOX_HALF_EXT[2]

        hsv       = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        red_mask  = self._red_mask(hsv)
        blue_mask = self._blue_mask(hsv)
        combined  = red_mask | blue_mask

        kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        detections = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_OBJECT_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            if M['m00'] == 0:
                continue
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])

            # ── ML coordinate prediction ──────────────────────────────────
            pad = 4
            x1  = max(0, x - pad);   y1 = max(0, y - pad)
            x2  = min(bgr.shape[1], x + w + pad)
            y2  = min(bgr.shape[0], y + h + pad)
            roi = bgr[y1:y2, x1:x2]

            if self.coord_predictor is not None:
                # Ensemble: pixel MLP + CNN patch
                patch_for_coord = roi if roi.size > 0 else None
                xy = self.coord_predictor.predict_ensemble(
                    cx, cy, patch_for_coord)
                world_pos = np.array([xy[0], xy[1], world_z])
            else:
                # Fallback: geometric back-projection
                world_pos = self.camera.pixel_to_world(cx, cy, world_z=world_z)

            # Build final world position.  We always use the canonical box
            # surface height (TABLE_HEIGHT + BOX_HALF_EXT[2]) for the z
            # component — the arm's pick() sequence uses this same constant
            # via GRASP_HEIGHT, so keeping them consistent avoids IK drift.
            box_surface_z = TABLE_HEIGHT + BOX_HALF_EXT[2]
            world_pos = np.array([world_pos[0], world_pos[1], box_surface_z])

            # Reject out-of-workspace predictions
            wx, wy = world_pos[0], world_pos[1]
            if not (-0.8 < wx < 0.8 and -0.8 < wy < 0.8):
                continue

            # ── Colour classification ─────────────────────────────────────
            roi_red  = red_mask [y:y+h, x:x+w]
            roi_blue = blue_mask[y:y+h, x:x+w]
            n_red    = cv2.countNonZero(roi_red)
            n_blue   = cv2.countNonZero(roi_blue)

            if n_red == 0 and n_blue == 0:
                continue

            pixel_label = 'red' if n_red >= n_blue else 'blue'
            pixel_conf  = max(n_red, n_blue) / (n_red + n_blue + 1e-6)

            # Default CNN result to pixel result in case ROI is unusable
            cnn_label = pixel_label
            cnn_conf  = pixel_conf

            if roi.size > 0:
                raw_label, raw_conf = self.classifier.predict(roi)
                if raw_label == "uncertain":
                    # CNN is unsure — keep pixel result as cnn_label but
                    # record the reduced confidence so fusion weights it lower
                    cnn_conf = raw_conf * 0.8
                else:
                    cnn_label = raw_label
                    cnn_conf  = raw_conf

            # Fusion: pixel vote wins when very decisive (>75 % of mask
            # pixels agree); otherwise trust the CNN.
            if pixel_conf > 0.75:
                label = pixel_label
                conf  = pixel_conf
            else:
                label = cnn_label
                conf  = cnn_conf

            det = Detection(
                label       = label,
                confidence  = conf,
                centroid_px = (cx, cy),
                world_pos   = world_pos,
                bbox        = (x, y, w, h),
                roi         = roi if roi.size > 0 else bgr[y:y+h, x:x+w]
            )
            detections.append(det)

        detections = self._deduplicate(detections, threshold_m=0.08)
        return detections

    # ─────────────────────────────────────── HSV masking ─────────────────────

    def _red_mask(self, hsv: np.ndarray) -> np.ndarray:
        lo1 = np.array(RED_HSV_RANGES[0][0], dtype=np.uint8)
        hi1 = np.array(RED_HSV_RANGES[0][1], dtype=np.uint8)
        lo2 = np.array(RED_HSV_RANGES[1][0], dtype=np.uint8)
        hi2 = np.array(RED_HSV_RANGES[1][1], dtype=np.uint8)
        return cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)

    def _blue_mask(self, hsv: np.ndarray) -> np.ndarray:
        lo = np.array(BLUE_HSV_RANGE[0], dtype=np.uint8)
        hi = np.array(BLUE_HSV_RANGE[1], dtype=np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def _colour_mask(self, hsv: np.ndarray) -> np.ndarray:
        return self._red_mask(hsv) | self._blue_mask(hsv)

    # ─────────────────────────────────────── deduplication ───────────────────

    def _deduplicate(self, detections: List[Detection],
                     threshold_m: float = 0.06) -> List[Detection]:
        kept = []
        for det in sorted(detections, key=lambda d: -d.confidence):
            too_close = False
            for k in kept:
                dist = np.linalg.norm(det.world_pos[:2] - k.world_pos[:2])
                if dist < threshold_m:
                    too_close = True
                    break
            if not too_close:
                kept.append(det)
        return kept

    # ─────────────────────────────────────── debug overlay ───────────────────

    def draw_detections(self, rgb: np.ndarray,
                        detections: List[Detection]) -> np.ndarray:
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for det in detections:
            x, y, w, h = det.bbox
            colour_bgr  = (30, 30, 200) if det.label == 'red' else (200, 60, 30)
            cv2.rectangle(vis, (x, y), (x + w, y + h), colour_bgr, 2)
            cx, cy = det.centroid_px
            cv2.circle(vis, (cx, cy), 5, colour_bgr, -1)
            text = f"{det.label} {det.confidence:.2f}"
            cv2.putText(vis, text, (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour_bgr, 1)
            wp = det.world_pos
            method = "ML" if self.coord_predictor is not None else "geo"
            coord_text = f"({wp[0]:.2f},{wp[1]:.2f}) [{method}]"
            cv2.putText(vis, coord_text, (x, y + h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)
        return vis