"""
Baseline classifier: Linear Discriminant Analysis (LDA) on band-power features.

We use stratified 5-fold cross-validation — the data is split into 5 equal
folds, each fold used once as the test set while the other 4 train the model.
This gives a robust accuracy estimate without a separate held-out test set
(we don't have enough data to afford that luxury with only 200 trials).

Chance level: 25% (4 equally likely classes).

Usage:
    python src/train_baseline.py
"""

import numpy as np
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report)
import matplotlib
matplotlib.use("Agg")  # no display needed — saves to file
import matplotlib.pyplot as plt
import seaborn as sns

# --- Paths ---
FEATURES_FILE = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_features.npz")
OUT_CM        = Path("results/confusion_matrix_lda.png")

CLASS_NAMES = ["up", "down", "left", "right"]
CHANCE      = 0.25
N_FOLDS     = 5


def main():
    # --- Load features ---
    print("Loading features...")
    data = np.load(FEATURES_FILE)
    X, y = data["X"], data["y"]
    print(f"  X: {X.shape},  y: {y.shape}")
    print(f"  Class distribution: { {n: int(np.sum(y==i)) for i,n in enumerate(CLASS_NAMES)} }")

    # --- Build pipeline ---
    # StandardScaler: zero-mean, unit-variance per feature.
    # Important because band-power values vary enormously across bands and
    # channels — LDA assumes features are on a comparable scale.
    # LDA with shrinkage ('ledoit_wolf'): regularises the covariance estimate,
    # which matters when n_features (680) is large relative to n_trials (200).
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda",    LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")),
    ])

    # --- Cross-validation ---
    # cross_val_predict runs CV and collects out-of-fold predictions,
    # so every trial is predicted exactly once on data the model never saw.
    print(f"\nRunning {N_FOLDS}-fold stratified cross-validation...")
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)

    # --- Results ---
    acc = accuracy_score(y, y_pred)
    print(f"\n{'='*40}")
    print(f"  Accuracy:     {acc*100:.1f}%")
    print(f"  Chance level: {CHANCE*100:.1f}%")
    print(f"  Above chance: {(acc - CHANCE)*100:+.1f} percentage points")
    print(f"{'='*40}")

    print("\nPer-class breakdown:")
    print(classification_report(y, y_pred, target_names=CLASS_NAMES))

    # --- Confusion matrix ---
    cm = confusion_matrix(y, y_pred)
    OUT_CM.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"LDA — {acc*100:.1f}% accuracy  (chance = 25%)")
    plt.tight_layout()
    plt.savefig(OUT_CM, dpi=150)
    plt.close()
    print(f"\nConfusion matrix saved to: {OUT_CM}")
    print("\nDone.")


if __name__ == "__main__":
    main()
