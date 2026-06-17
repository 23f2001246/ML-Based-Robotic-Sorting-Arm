# evaluate.py — FIXED VERSION (handles uncertainty properly)

import matplotlib
matplotlib.use('Agg')

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             classification_report, ConfusionMatrixDisplay)

from classifier import ColourClassifier, _generate_synthetic_patch, extract_hsv_features


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────

def generate_eval_dataset(n_per_class: int = 300):
    X, y, patches = [], [], []
    for i, label in enumerate(['red', 'blue']):
        for _ in range(n_per_class):
            patch = _generate_synthetic_patch(label, noise_std=35.0)
            feat  = extract_hsv_features(patch)
            X.append(feat)
            y.append(i)
            patches.append((patch, label))
    return np.array(X), np.array(y), patches


# ─────────────────────────────────────────────────────────────
# Prediction helpers (FIXED)
# ─────────────────────────────────────────────────────────────

def _predict_all(clf, patches_labels):
    label2i = {'red': 0, 'blue': 1}
    preds = []

    for patch, _ in patches_labels:
        label, conf = clf.predict(patch)

        if label == "uncertain":
            preds.append(-1)  # mark uncertain
        else:
            preds.append(label2i[label])

    return np.array(preds)


def _predict_proba_all(clf, patches_labels):
    probas = []

    for patch, _ in patches_labels:
        label, conf = clf.predict(patch)

        # Convert to P(blue)
        if label == "blue":
            p_blue = conf
        elif label == "red":
            p_blue = 1.0 - conf
        else:
            # uncertain → neutral probability
            p_blue = 0.5

        probas.append(p_blue)

    return np.array(probas)


# ─────────────────────────────────────────────────────────────
# Plot functions (FIXED)
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(clf, patches_labels, y, ax):
    preds = _predict_all(clf, patches_labels)

    valid_idx = preds != -1
    y_valid   = y[valid_idx]
    p_valid   = preds[valid_idx]

    cm = confusion_matrix(y_valid, p_valid)

    disp = ConfusionMatrixDisplay(cm, display_labels=['Red', 'Blue'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title("Confusion Matrix", fontsize=13, fontweight='bold')


def plot_roc_curve(clf, patches_labels, y, ax):
    probas = _predict_proba_all(clf, patches_labels)
    fpr, tpr, _ = roc_curve(y, probas)
    roc_auc = auc(fpr, tpr)

    ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--')

    ax.set_title("ROC Curve", fontsize=13, fontweight='bold')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc='lower right')


def plot_pca_decision_boundary(clf, X, y, ax):
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)

    x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
    y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_orig = pca.inverse_transform(grid)

    Z = clf.pipeline.predict(grid_orig).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3)
    ax.scatter(X2[:, 0], X2[:, 1], c=y, s=8)

    ax.set_title("PCA Decision Boundary")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")


def plot_sample_patches(patches_labels, clf, ax_arr, n=8):
    indices = np.random.choice(len(patches_labels), n, replace=False)

    for i, idx in enumerate(indices):
        patch, true_label = patches_labels[idx]
        pred_label, conf = clf.predict(patch)

        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        ax_arr[i].imshow(rgb)

        if pred_label == "uncertain":
            color = "orange"
        else:
            color = "green" if pred_label == true_label else "red"

        ax_arr[i].set_title(f"T:{true_label}\nP:{pred_label}\n{conf:.2f}",
                           color=color, fontsize=7)
        ax_arr[i].axis('off')


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    clf = ColourClassifier()
    clf.load()

    print("[Eval] Generating dataset...")
    X, y, patches_labels = generate_eval_dataset()

    preds = _predict_all(clf, patches_labels)

    # ---- Handle uncertainty ----
    valid_idx = preds != -1
    y_valid   = y[valid_idx]
    p_valid   = preds[valid_idx]

    uncertain_count = np.sum(preds == -1)

    print(f"\n[Eval] Uncertain: {uncertain_count}/{len(preds)} "
          f"({100*uncertain_count/len(preds):.2f}%)")

    print("\n[Eval] Classification Report (excluding uncertain):")
    print(classification_report(y_valid, p_valid, target_names=['Red', 'Blue']))

    # ---- Plots ----
    fig = plt.figure(figsize=(16, 6))

    gs = fig.add_gridspec(1, 3)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    plot_confusion_matrix(clf, patches_labels, y, ax1)
    plot_roc_curve(clf, patches_labels, y, ax2)
    plot_pca_decision_boundary(clf, X, y, ax3)

    plt.tight_layout()
    fig.savefig("eval_results.png")

    fig2, axes = plt.subplots(1, 8, figsize=(16, 2))
    plot_sample_patches(patches_labels, clf, axes)
    plt.tight_layout()
    fig2.savefig("eval_patches.png")

    print("[Eval] Done.")


if __name__ == "__main__":
    main()