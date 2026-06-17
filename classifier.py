"""
classifier.py — CNN-based colour classifier for red/blue box sorting.

Architecture
------------
Input  : BGR patch resized to (32, 32, 3)
Model  : small CNN with 3 conv blocks + MLP head → 2-class softmax
         ~60 k parameters; trains in ~30 s on CPU

The original SVM pipeline is kept as a fallback / baseline so that
train_from_captures() still works if called from data_collector.py.

Public API (unchanged from original)
-------------------------------------
  clf = ColourClassifier()
  clf.train_synthetic()        # train CNN on synthetic HSV patches
  clf.save()

  clf = ColourClassifier()
  clf.load()
  label, conf = clf.predict(roi_bgr)
"""

from __future__ import annotations
import numpy as np
import cv2
import pickle
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report

from config import (
    CLASSIFIER_PATH, HSV_BINS,
    RED_HSV_RANGES, BLUE_HSV_RANGE
)

# ── CNN hyper-params ──────────────────────────────────────────────────────────
PATCH_SIZE   = 32
CNN_EPOCHS   = 80
CNN_BATCH    = 64
CNN_LR       = 1e-3


# ─────────────────────────────────────────────────────────────────────────────
#  CNN model
# ─────────────────────────────────────────────────────────────────────────────

class _ColourCNN(nn.Module):
    """
    Input : (B, 3, 32, 32)  — BGR patch normalised to [0,1]
    Output: (B, 2)           — logits for [red, blue]
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),          # 16×16

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),          # 8×8

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                               # 4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64),          nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────────────────────────
#  Feature extraction (kept for SVM fallback / evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def extract_hsv_features(bgr_patch: np.ndarray) -> np.ndarray:
    """54-D HSV histogram + stats vector (unchanged from original)."""
    if bgr_patch is None or bgr_patch.size == 0:
        return np.zeros(54, dtype=np.float32)
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    feats = []
    for channel, max_val in [(h, 180), (s, 256), (v, 256)]:
        hist, _ = np.histogram(channel.flatten(), bins=HSV_BINS,
                               range=(0, max_val))
        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        feats.append(hist)
    for channel in [h, s, v]:
        feats.append([channel.mean() / 255.0, channel.std() / 255.0])
    return np.concatenate(feats).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Synthetic patch generation
# ─────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_patch(label: str, size: int = PATCH_SIZE,
                             noise_std: float = 25.0) -> np.ndarray:
    """Generate more realistic BGR patch with overlap + lighting variation."""

    # --- 1. Hue distribution (introduce overlap) ---
    if label == 'red':
        h = np.random.choice([
            np.random.randint(0, 10),
            np.random.randint(170, 180),
            np.random.randint(10, 25)   # 🔥 overlap region
        ])
    else:
        h = int(np.clip(np.random.normal(115, 15), 80, 140))  # 🔥 wider spread

    # --- 2. Saturation + Value (lighting variation) ---
    s = int(np.clip(np.random.normal(180, 50), 60, 255))
    v = int(np.clip(np.random.normal(160, 70), 40, 255))

    hsv_patch = np.full((size, size, 3), [h, s, v], dtype=np.uint8)

    # --- 3. Add strong noise ---
    noise = np.random.randint(-noise_std, noise_std + 1,
                              hsv_patch.shape, dtype=np.int16)
    hsv_patch = np.clip(hsv_patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Clamp hue
    hsv_patch[:, :, 0] = np.clip(hsv_patch[:, :, 0], 0, 179)

    # --- 4. Convert to BGR ---
    patch = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)

    # --- 5. Add blur (camera realism) ---
    if np.random.rand() < 0.5:
        patch = cv2.GaussianBlur(patch, (3, 3), 0)

    # --- 6. Add brightness shift ---
    if np.random.rand() < 0.5:
        alpha = np.random.uniform(0.6, 1.4)
        patch = np.clip(patch * alpha, 0, 255).astype(np.uint8)

    # --- 7. Random color confusion (hard cases 🔥) ---
    if np.random.rand() < 0.15:
        # introduce purple / ambiguous colors
        mix = np.random.randint(50, 150)
        patch[:, :, 0] = (patch[:, :, 0] + mix) % 255

    return patch

def _patch_to_tensor(bgr_patch: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 → (1, 3, 32, 32) float tensor."""
    patch = cv2.resize(bgr_patch, (PATCH_SIZE, PATCH_SIZE))
    t = torch.tensor(patch.astype(np.float32) / 255.0
                     ).permute(2, 0, 1).unsqueeze(0)
    return t


# ─────────────────────────────────────────────────────────────────────────────
#  Classifier
# ─────────────────────────────────────────────────────────────────────────────

class ColourClassifier:
    """
    CNN-based colour classifier.
    Primary model : _ColourCNN (PyTorch)
    Fallback model: SVM pipeline (scikit-learn) — used only when CNN
                    is unavailable (e.g. loaded from old pickle).
    """

    LABELS  = ['red', 'blue']
    LABEL2I = {'red': 0, 'blue': 1}
    I2LABEL = {0: 'red', 1: 'blue'}

    def __init__(self):
        self.cnn: _ColourCNN | None = None
        # SVM pipeline kept for backwards compat / data_collector.py
        self.pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svm',    SVC(kernel='rbf', C=10.0, gamma='scale',
                           probability=True, random_state=42))
        ])
        self._trained    = False
        self._use_cnn    = False

    # ── Training ──────────────────────────────────────────────────────────────

    def train_synthetic(self, n_samples_per_class: int = 800,
                        cv_folds: int = 5, verbose: bool = True):
        """
        Generate synthetic patches, train the CNN (primary) and SVM (fallback).
        """
        patches, labels = [], []
        for label in self.LABELS:
            for _ in range(n_samples_per_class):
                patches.append(_generate_synthetic_patch(label))
                labels.append(self.LABEL2I[label])

        if verbose:
            print(f"[Classifier] Training CNN on {len(patches)} synthetic samples …")

        self._train_cnn(patches, labels, verbose)

        # Also train SVM as fallback (uses HSV features)
        X = np.array([extract_hsv_features(p) for p in patches], dtype=np.float32)
        y = np.array(labels, dtype=np.int32)
        scores = cross_val_score(self.pipeline, X, y,
                                 cv=cv_folds, scoring='accuracy')
        if verbose:
            print(f"[Classifier] SVM CV accuracy: "
                  f"{scores.mean():.4f} ± {scores.std():.4f}")
        self.pipeline.fit(X, y)
        self._trained = True

        if verbose:
            preds_svm = self.pipeline.predict(X)
            print("[Classifier] SVM report:")
            print(classification_report(y, preds_svm, target_names=self.LABELS))

    def _train_cnn(self, patches: list, labels: list, verbose: bool = True):
        imgs = np.stack([
            cv2.resize(p, (PATCH_SIZE, PATCH_SIZE)).astype(np.float32) / 255.0
            for p in patches
        ])
        X = torch.tensor(imgs).permute(0, 3, 1, 2)   # BHWC → BCHW
        y = torch.tensor(labels, dtype=torch.long)

        self.cnn = _ColourCNN()
        opt      = optim.Adam(self.cnn.parameters(), lr=CNN_LR)
        sched    = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CNN_EPOCHS)
        loss_fn  = nn.CrossEntropyLoss()

        ds = TensorDataset(X, y)
        dl = DataLoader(ds, batch_size=CNN_BATCH, shuffle=True)

        self.cnn.train()
        for epoch in range(CNN_EPOCHS):
            total, correct = 0.0, 0
            for xb, yb in dl:
                opt.zero_grad()
                logits = self.cnn(xb)
                loss   = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                total   += loss.item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()
            sched.step()
            if verbose and (epoch + 1) % 20 == 0:
                acc = correct / len(patches)
                print(f"  [CNN] Epoch {epoch+1:3d}/{CNN_EPOCHS}  "
                      f"loss={total/len(patches):.4f}  acc={acc:.4f}")

        self.cnn.eval()
        self._use_cnn = True

    def train_from_captures(self, patches_labels: list, verbose: bool = True):
        """Train from real PyBullet captures (list of (bgr_patch, label_str))."""
        patches = [p for p, _ in patches_labels]
        labels  = [self.LABEL2I[l] for _, l in patches_labels]

        if verbose:
            print(f"[Classifier] Training CNN on {len(patches)} captured samples …")
        self._train_cnn(patches, labels, verbose)

        X = np.array([extract_hsv_features(p) for p in patches], dtype=np.float32)
        y = np.array(labels, dtype=np.int32)
        scores = cross_val_score(self.pipeline, X, y, cv=3, scoring='accuracy')
        if verbose:
            print(f"[Classifier] SVM CV accuracy: "
                  f"{scores.mean():.4f} ± {scores.std():.4f}")
        self.pipeline.fit(X, y)
        self._trained = True

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, bgr_patch: np.ndarray):
        """
        Classify a BGR image patch.

        Returns (label: str, confidence: float).
        Uses CNN if trained, falls back to SVM.
        """
        if not self._trained:
            raise RuntimeError(
                "Classifier not trained. Call train_synthetic() or load().")

        if self._use_cnn and self.cnn is not None:
            return self._predict_cnn(bgr_patch)
        return self._predict_svm(bgr_patch)

    def _predict_cnn(self, bgr_patch: np.ndarray):
        t = _patch_to_tensor(bgr_patch)
        with torch.no_grad():
            logits = self.cnn(t)
            proba  = torch.softmax(logits, dim=1).numpy()[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        if conf < 0.65:
            return "uncertain", conf

        return self.I2LABEL[idx], conf

    def _predict_svm(self, bgr_patch: np.ndarray):
        feat  = extract_hsv_features(bgr_patch).reshape(1, -1)
        proba = self.pipeline.predict_proba(feat)[0]
        idx   = int(np.argmax(proba))
        return self.I2LABEL[idx], float(proba[idx])

    def predict_batch(self, patches: list):
        """Classify multiple BGR patches at once."""
        if self._use_cnn and self.cnn is not None:
            imgs = np.stack([
                cv2.resize(p, (PATCH_SIZE, PATCH_SIZE)).astype(np.float32) / 255.0
                for p in patches
            ])
            X = torch.tensor(imgs).permute(0, 3, 1, 2)
            with torch.no_grad():
                logits = self.cnn(X)
                probas = torch.softmax(logits, dim=1).numpy()
            results = []
            for proba in probas:
                idx = int(np.argmax(proba))
                results.append((self.I2LABEL[idx], float(proba[idx])))
            return results

        # SVM fallback
        feats  = np.array([extract_hsv_features(p) for p in patches],
                          dtype=np.float32)
        probas = self.pipeline.predict_proba(feats)
        results = []
        for proba in probas:
            idx = int(np.argmax(proba))
            results.append((self.I2LABEL[idx], float(proba[idx])))
        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = CLASSIFIER_PATH):
        payload = {
            'cnn_state':   self.cnn.state_dict() if self.cnn else None,
            'pipeline':    self.pipeline,
            'trained':     self._trained,
            'use_cnn':     self._use_cnn,
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"[Classifier] Saved to {path}")

    def load(self, path: str = CLASSIFIER_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(path, 'rb') as f:
            data = pickle.load(f)

        if data.get('cnn_state') is not None:
            self.cnn = _ColourCNN()
            self.cnn.load_state_dict(data['cnn_state'])
            self.cnn.eval()
            self._use_cnn = True
        else:
            self._use_cnn = False

        self.pipeline = data['pipeline']
        self._trained = data['trained']
        print(f"[Classifier] Loaded from {path} "
              f"(CNN={'yes' if self._use_cnn else 'no (SVM fallback)'})")


# ─── Quick standalone test ────────────────────────────────────────────────────

if __name__ == '__main__':
    clf = ColourClassifier()
    clf.train_synthetic(n_samples_per_class=1000, verbose=True)
    clf.save()

    test_red  = _generate_synthetic_patch('red')
    test_blue = _generate_synthetic_patch('blue')
    for patch, true_label in [(test_red, 'red'), (test_blue, 'blue')]:
        pred, conf = clf.predict(patch)
        status = '✓' if pred == true_label else '✗'
        print(f"  {status} True={true_label}, Pred={pred}, Conf={conf:.3f}")
    cv2.imwrite("red_patch.png", test_red)
    cv2.imwrite("blue_patch.png", test_blue)