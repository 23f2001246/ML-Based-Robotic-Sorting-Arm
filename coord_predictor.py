"""
coord_predictor.py — ML-based 2-D world-coordinate predictor.

Architecture
------------
Input  : cropped BGR patch of one detected object  (resized to PATCH_SIZE)
Output : (x, y) world coordinates in metres

Model  : lightweight CNN feature extractor → MLP regression head
         ~50 k parameters, trains in < 60 s on CPU

Training data
-------------
Generated entirely inside PyBullet (DIRECT mode):
  • Spawn a single box at a random (x, y) inside the reachable ring
  • Capture the overhead camera image
  • Run HSV segmentation to find the box centroid pixel
  • Store (centroid_pixel_u, centroid_pixel_v, x_world, y_world)
  • Repeat for N_TRAIN_SAMPLES positions

Two helper objects are exported:
  CoordPredictor   — wraps the CNN+MLP, train / predict / save / load
  PixelRegressor   — thin sklearn-style wrapper used internally

Usage
-----
  # Train and save
  pred = CoordPredictor()
  pred.train()          # spawns PyBullet DIRECT, collects data, fits model
  pred.save()

  # Inference (from main pipeline)
  pred = CoordPredictor()
  pred.load()
  xy = pred.predict_from_pixel(u, v)   # → np.array([x, y])
"""

from __future__ import annotations
import os
import math
import pickle
import random
import time

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import pybullet as p
import pybullet_data

from config import (
    GRAVITY, TABLE_HEIGHT, TABLE_HALF_EXT, TABLE_RGBA,
    BOX_HALF_EXT, BOX_MASS, RED_RGBA, BLUE_RGBA,
    BOX_SPAWN_RMIN, BOX_SPAWN_RMAX, BOX_SPAWN_AMIN, BOX_SPAWN_AMAX,
    CAM_TARGET, CAM_DISTANCE, CAM_YAW, CAM_PITCH, CAM_ROLL,
    CAM_FOV, CAM_NEAR, CAM_FAR,
    IMG_WIDTH, IMG_HEIGHT,
    RED_HSV_RANGES, BLUE_HSV_RANGE,
)

# ── Constants ─────────────────────────────────────────────────────────────────
COORD_MODEL_PATH  = "coord_predictor.pkl"
N_TRAIN_SAMPLES   = 3000          # box positions to sample for training
N_VAL_SAMPLES     = 200
PATCH_SIZE        = 32            # pixels; input to CNN
TRAIN_EPOCHS      = 100
BATCH_SIZE        = 64
LR                = 3e-3


# ─────────────────────────────────────────────────────────────────────────────
#  Tiny CNN regression model
# ─────────────────────────────────────────────────────────────────────────────

class _TinyCNN(nn.Module):
    """
    Input : (B, 3, PATCH_SIZE, PATCH_SIZE)   — normalised float [0,1]
    Output: (B, 2)                            — (x_world, y_world) in metres
    """
    def __init__(self):
        super().__init__()
        ps = PATCH_SIZE
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # ps/2
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # ps/4
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # ps/8
        )
        flat = 64 * (ps // 8) * (ps // 8)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.regressor(self.features(x))


# ─────────────────────────────────────────────────────────────────────────────
#  Also train a simple pixel-coordinate MLP (fast, no PyBullet patches needed)
#  This is the primary inference path during pick-and-place.
# ─────────────────────────────────────────────────────────────────────────────

class _PixelMLP(nn.Module):
    """
    Input : (B, 2)  — (u_norm, v_norm) ∈ [0,1]
    Output: (B, 2)  — (x_world, y_world) in metres

    Learns the camera back-projection function purely from data.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),  nn.Tanh(),
            nn.Linear(64, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
#  Data collection helpers (minimal PyBullet scene)
# ─────────────────────────────────────────────────────────────────────────────

def _setup_minimal_sim():
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, GRAVITY)
    p.loadURDF("plane.urdf")
    # table
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXT)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXT,
                              rgbaColor=TABLE_RGBA)
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                      baseVisualShapeIndex=vis,
                      basePosition=[0, 0, TABLE_HEIGHT - TABLE_HALF_EXT[2]])
    return client


def _capture(view_mat, proj_mat):
    _, _, px, _, _ = p.getCameraImage(
        IMG_WIDTH, IMG_HEIGHT, view_mat, proj_mat,
        renderer=p.ER_TINY_RENDERER
    )
    rgba = np.array(px, dtype=np.uint8).reshape(IMG_HEIGHT, IMG_WIDTH, 4)
    return cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)


def _find_centroid_hsv(bgr: np.ndarray, label: str = 'red'):
    """
    Return (u, v) centroid of a box via HSV threshold, or None.
    Works for both 'red' and 'blue' boxes.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if label == 'red':
        lo1 = np.array(RED_HSV_RANGES[0][0], dtype=np.uint8)
        hi1 = np.array(RED_HSV_RANGES[0][1], dtype=np.uint8)
        lo2 = np.array(RED_HSV_RANGES[1][0], dtype=np.uint8)
        hi2 = np.array(RED_HSV_RANGES[1][1], dtype=np.uint8)
        mask = cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)
    else:
        lo = np.array(BLUE_HSV_RANGE[0], dtype=np.uint8)
        hi = np.array(BLUE_HSV_RANGE[1], dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20:
        return None
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None
    return int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])


def collect_training_data(n_samples: int = N_TRAIN_SAMPLES,
                          verbose: bool = True):
    """
    Returns
    -------
    pixels : (N, 2) float32  — (u_norm, v_norm) ∈ [0,1]
    coords : (N, 2) float32  — (x_world, y_world) metres
    patches: list of (PATCH_SIZE, PATCH_SIZE, 3) uint8 BGR  (for CNN)
    """
    client = _setup_minimal_sim()

    view_mat = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=CAM_TARGET,
        distance=CAM_DISTANCE,
        yaw=CAM_YAW, pitch=CAM_PITCH, roll=CAM_ROLL,
        upAxisIndex=2
    )
    proj_mat = p.computeProjectionMatrixFOV(
        fov=CAM_FOV,
        aspect=IMG_WIDTH / IMG_HEIGHT,
        nearVal=CAM_NEAR, farVal=CAM_FAR
    )

    pixels, coords, patches = [], [], []
    attempts = 0
    colour_cycle = ['red', 'blue']

    while len(pixels) < n_samples:
        attempts += 1
        label = colour_cycle[attempts % 2]
        rgba  = RED_RGBA if label == 'red' else BLUE_RGBA

        r_frac = random.random()
        r = BOX_SPAWN_RMIN + (BOX_SPAWN_RMAX - BOX_SPAWN_RMIN) * (r_frac ** 0.6)
        a = random.uniform(BOX_SPAWN_AMIN, BOX_SPAWN_AMAX)
        x = r * math.cos(a)
        y = r * math.sin(a)
        z = TABLE_HEIGHT + BOX_HALF_EXT[2]

        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=BOX_HALF_EXT)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=BOX_HALF_EXT,
                                  rgbaColor=rgba)
        box_id = p.createMultiBody(baseMass=0,
                                   baseCollisionShapeIndex=col,
                                   baseVisualShapeIndex=vis,
                                   basePosition=[x, y, z])
        for _ in range(10):
            p.stepSimulation()

        bgr = _capture(view_mat, proj_mat)
        centroid = _find_centroid_hsv(bgr, label)

        p.removeBody(box_id)

        if centroid is None:
            continue

        u, v = centroid
        u_norm = u / IMG_WIDTH
        v_norm = v / IMG_HEIGHT

        # Crop patch around centroid for CNN
        pad = PATCH_SIZE // 2
        x1 = max(0, u - pad); x2 = min(IMG_WIDTH,  u + pad)
        y1 = max(0, v - pad); y2 = min(IMG_HEIGHT, v + pad)
        patch = bgr[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE))

        pixels.append([u_norm, v_norm])
        coords.append([x, y])
        patches.append(patch)

        if verbose and len(pixels) % 200 == 0:
            print(f"  [CoordPredictor] Collected {len(pixels)}/{n_samples} samples "
                  f"({attempts} attempts)")

    p.disconnect(client)

    if verbose:
        print(f"  [CoordPredictor] Collection done — "
              f"{len(pixels)} samples from {attempts} attempts")

    return (np.array(pixels,  dtype=np.float32),
            np.array(coords,  dtype=np.float32),
            patches)


# ─────────────────────────────────────────────────────────────────────────────
#  Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def _train_pixel_mlp(pixels: np.ndarray, coords: np.ndarray,
                     verbose: bool = True) -> _PixelMLP:
    model = _PixelMLP()
    opt   = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_EPOCHS)
    loss_fn = nn.HuberLoss(delta=0.01)

    Xp = torch.tensor(pixels)
    yc = torch.tensor(coords)
    ds = TensorDataset(Xp, yc)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(TRAIN_EPOCHS):
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        if verbose and (epoch + 1) % 20 == 0:
            avg = total / len(pixels)
            print(f"    Epoch {epoch+1:3d}/{TRAIN_EPOCHS}  loss={avg:.6f}")

    return model


def _train_cnn(patches: list, coords: np.ndarray,
               verbose: bool = True) -> _TinyCNN:
    # Convert patches → float tensor (B, C, H, W)
    imgs = np.stack([p.astype(np.float32) / 255.0 for p in patches])
    imgs = torch.tensor(imgs).permute(0, 3, 1, 2)  # BHWC → BCHW
    yc   = torch.tensor(coords)

    model   = _TinyCNN()
    opt     = optim.Adam(model.parameters(), lr=LR * 0.5)
    sched   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_EPOCHS)
    loss_fn = nn.HuberLoss(delta=0.02)

    ds = TensorDataset(imgs, yc)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(TRAIN_EPOCHS):
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        if verbose and (epoch + 1) % 20 == 0:
            avg = total / len(patches)
            print(f"    [CNN] Epoch {epoch+1:3d}/{TRAIN_EPOCHS}  loss={avg:.6f}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Public class
# ─────────────────────────────────────────────────────────────────────────────

class CoordPredictor:
    """
    Predicts (x_world, y_world) from either:
      • a centroid pixel (u, v)          → uses PixelMLP  (fast, primary path)
      • a cropped BGR patch              → uses TinyCNN   (secondary / ensemble)

    After training both models are available; predictions are ensembled
    (equal weight) when a patch is supplied, otherwise pixel-MLP only.
    """

    def __init__(self):
        self.pixel_mlp: _PixelMLP | None = None
        self.cnn:       _TinyCNN  | None = None
        self._trained  = False
        # Coordinate normalisation (fitted on training coords)
        self._coord_mean = np.zeros(2, dtype=np.float32)
        self._coord_std  = np.ones(2,  dtype=np.float32)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, n_samples: int = N_TRAIN_SAMPLES,
              train_cnn: bool = True, verbose: bool = True):
        print(f"\n[CoordPredictor] Collecting {n_samples} training samples …")
        pixels, coords, patches = collect_training_data(n_samples, verbose)

        # Fit coordinate normalisation
        self._coord_mean = coords.mean(axis=0)
        self._coord_std  = coords.std(axis=0).clip(min=1e-6)
        coords_norm      = (coords - self._coord_mean) / self._coord_std

        print("[CoordPredictor] Training PixelMLP …")
        self.pixel_mlp = _train_pixel_mlp(pixels, coords_norm, verbose)

        if train_cnn:
            print("[CoordPredictor] Training TinyCNN …")
            self.cnn = _train_cnn(patches, coords_norm, verbose)

        self._trained = True
        self._evaluate(pixels, coords, patches, verbose)

    def _evaluate(self, pixels, coords, patches, verbose):
        """Quick evaluation on training data (just to report MAE)."""
        with torch.no_grad():
            p_in = torch.tensor(pixels)
            pred_norm = self.pixel_mlp(p_in).numpy()
        pred_xy = pred_norm * self._coord_std + self._coord_mean
        mae = np.abs(pred_xy - coords).mean(axis=0)
        if verbose:
            print(f"[CoordPredictor] PixelMLP train MAE: "
                  f"x={mae[0]*100:.1f} cm, y={mae[1]*100:.1f} cm")

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_from_pixel(self, u: int, v: int) -> np.ndarray:
        """
        Primary inference path.  Fast O(1) — just a forward pass.

        Returns np.ndarray([x_world, y_world]) in metres.
        """
        if not self._trained:
            raise RuntimeError("CoordPredictor not trained. Call train() or load().")
        u_norm = np.float32(u / IMG_WIDTH)
        v_norm = np.float32(v / IMG_HEIGHT)
        inp    = torch.tensor([[u_norm, v_norm]])
        with torch.no_grad():
            pred_norm = self.pixel_mlp(inp).numpy()[0]
        return pred_norm * self._coord_std + self._coord_mean  # (x, y)

    def predict_from_patch(self, bgr_patch: np.ndarray) -> np.ndarray:
        """
        CNN-based inference from a cropped image patch.
        Falls back to None if CNN not available.
        """
        if self.cnn is None:
            return None
        patch = cv2.resize(bgr_patch, (PATCH_SIZE, PATCH_SIZE))
        img   = torch.tensor(patch.astype(np.float32) / 255.0
                             ).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            pred_norm = self.cnn(img).numpy()[0]
        return pred_norm * self._coord_std + self._coord_mean

    def predict_ensemble(self, u: int, v: int,
                         bgr_patch: np.ndarray | None = None) -> np.ndarray:
        """
        Ensemble pixel-MLP + CNN if patch available.
        """
        mlp_xy = self.predict_from_pixel(u, v)
        if bgr_patch is not None and self.cnn is not None:
            cnn_xy = self.predict_from_patch(bgr_patch)
            if cnn_xy is not None:
                return 0.5 * mlp_xy + 0.5 * cnn_xy
        return mlp_xy

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = COORD_MODEL_PATH):
        payload = {
            'pixel_mlp_state': self.pixel_mlp.state_dict() if self.pixel_mlp else None,
            'cnn_state':       self.cnn.state_dict()       if self.cnn       else None,
            'coord_mean':      self._coord_mean,
            'coord_std':       self._coord_std,
            'trained':         self._trained,
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"[CoordPredictor] Saved to {path}")

    def load(self, path: str = COORD_MODEL_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")
        with open(path, 'rb') as f:
            payload = pickle.load(f)

        if payload['pixel_mlp_state'] is not None:
            self.pixel_mlp = _PixelMLP()
            self.pixel_mlp.load_state_dict(payload['pixel_mlp_state'])
            self.pixel_mlp.eval()

        if payload['cnn_state'] is not None:
            self.cnn = _TinyCNN()
            self.cnn.load_state_dict(payload['cnn_state'])
            self.cnn.eval()

        self._coord_mean = payload['coord_mean']
        self._coord_std  = payload['coord_std']
        self._trained    = payload['trained']
        print(f"[CoordPredictor] Loaded from {path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    pred = CoordPredictor()
    pred.train(n_samples=N_TRAIN_SAMPLES, train_cnn=True, verbose=True)
    pred.save()
    print("\n[CoordPredictor] Done — model saved.")