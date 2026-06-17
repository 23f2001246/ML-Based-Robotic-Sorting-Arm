"""
data_collector.py — Collects real PyBullet image patches for fine-tuning.

Usage:
    python data_collector.py --samples 200 --output patches.pkl

How it works:
  • Spawns boxes one at a time in the scene
  • Captures the overhead camera view
  • Detects the box via HSV thresholding
  • Saves the cropped BGR patch with its true label
  • After collection, trains a new classifier on captured data and saves it

This produces a domain-specific dataset that perfectly matches the sim
lighting and textures — better than purely synthetic data.
"""

import argparse
import pickle
import numpy as np
import pybullet as p
import pybullet_data
import cv2
import random
from config import *
from camera import Camera
from classifier import ColourClassifier


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples',   type=int, default=200,
                    help="Number of patches to collect per colour")
    ap.add_argument('--output',    type=str, default='patches.pkl')
    ap.add_argument('--show',      action='store_true',
                    help="Show each captured patch")
    return ap.parse_args()


def spawn_single_box(label: str):
    """Spawn one box in the centre of the table and return its body ID."""
    rgba = RED_RGBA if label == 'red' else BLUE_RGBA
    x    = random.uniform(-0.15, 0.15)
    y    = random.uniform(-0.15, 0.15)
    z    = TABLE_HEIGHT + BOX_HALF_EXT[2]

    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=BOX_HALF_EXT)
    vis = p.createVisualShape(p.GEOM_BOX,   halfExtents=BOX_HALF_EXT,
                              rgbaColor=rgba)
    body = p.createMultiBody(
        baseMass=BOX_MASS,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=[x, y, z]
    )
    return body


def detect_box_roi(bgr: np.ndarray, label: str):
    """
    Find the bounding box of the coloured object via HSV threshold.
    Returns the cropped ROI or None if not found.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if label == 'red':
        lo1 = np.array(RED_HSV_RANGES[0][0]); hi1 = np.array(RED_HSV_RANGES[0][1])
        lo2 = np.array(RED_HSV_RANGES[1][0]); hi2 = np.array(RED_HSV_RANGES[1][1])
        mask = cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)
    else:
        lo = np.array(BLUE_HSV_RANGE[0]); hi = np.array(BLUE_HSV_RANGE[1])
        mask = cv2.inRange(hsv, lo, hi)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_OBJECT_AREA:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    pad = 8
    roi = bgr[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
    return roi


def collect(args):
    # ── Setup minimal scene ──────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, GRAVITY)
    p.loadURDF("plane.urdf")

    # Create table
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXT)
    vis = p.createVisualShape(p.GEOM_BOX,   halfExtents=TABLE_HALF_EXT,
                              rgbaColor=TABLE_RGBA)
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                      baseVisualShapeIndex=vis,
                      basePosition=[0, 0, TABLE_HEIGHT - TABLE_HALF_EXT[2]])

    camera = Camera()
    dataset = []   # list of (bgr_patch, label)

    labels = ['red'] * args.samples + ['blue'] * args.samples
    random.shuffle(labels)

    print(f"[DataCollector] Collecting {2 * args.samples} patches …")

    for i, label in enumerate(labels):
        # Spawn box
        body_id = spawn_single_box(label)

        # Let it settle
        for _ in range(60):
            p.stepSimulation()

        # Capture
        rgb, _ = camera.capture()
        bgr    = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Detect ROI
        roi = detect_box_roi(bgr, label)

        if roi is not None and roi.size > 0:
            dataset.append((roi.copy(), label))
            if args.show:
                cv2.imshow(f"Patch ({label})", roi)
                cv2.waitKey(50)
        else:
            print(f"  [!] Sample {i}: ROI not found for {label} — skipping")

        # Remove box for next iteration
        p.removeBody(body_id)

        if (i + 1) % 50 == 0:
            print(f"  Collected {i+1}/{len(labels)} …")

    if args.show:
        cv2.destroyAllWindows()

    p.disconnect(client)
    print(f"[DataCollector] Collected {len(dataset)} valid patches")

    # Save raw patches
    with open(args.output, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"[DataCollector] Saved to {args.output}")

    # ── Retrain classifier on captured data ──────────────────────────────────
    print("\n[DataCollector] Retraining classifier on captured data …")
    clf = ColourClassifier()
    clf.train_from_captures(dataset, verbose=True)
    clf.save()
    print("[DataCollector] Done — classifier updated with real sim data!")

    return dataset


if __name__ == '__main__':
    args   = parse_args()
    data   = collect(args)
    print(f"\nFinal dataset size: {len(data)} patches")