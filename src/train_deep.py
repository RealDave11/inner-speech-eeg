"""
EEGNet: a compact CNN for EEG classification.

Architecture from Lawhern et al. (2018) "EEGNet: A Compact Convolutional Neural
Network for EEG-based Brain-Computer Interfaces." J. Neural Eng. 15(5).

The key design decisions that make EEGNet suited to EEG:
  1. Temporal convolution  — learns frequency filters from raw signal
  2. Depthwise convolution — learns spatial filters across channels (electrodes)
  3. Separable convolution — efficiently combines temporal + spatial information
  4. Very few parameters  — prevents overfitting on small datasets like ours

Input:  (batch, 1, n_channels, n_times)  — raw epoched EEG
Output: (batch, 4)                        — class logits (up/down/left/right)

Usage:
    python src/train_deep.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mne

# --- Paths ---
EPOCHS_FILE = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_epochs-epo.fif")
OUT_CM      = Path("results/confusion_matrix_eegnet.png")

CLASS_NAMES = ["up", "down", "left", "right"]
CHANCE      = 0.25

# --- Hyperparameters ---
N_FOLDS     = 5
EPOCHS_TRAIN = 100       # training epochs per fold
BATCH_SIZE  = 32
LR          = 1e-3
DROPOUT     = 0.5        # high dropout — regularises hard on small data

# EEGNet architecture parameters (from the paper)
F1          = 8          # number of temporal filters
D           = 2          # depth multiplier for depthwise conv (spatial filters = F1*D)
F2          = 16         # number of separable filters (= F1 * D)
KERN_LENGTH = 64         # temporal kernel length (~0.5× sampling rate is typical)


class EEGNet(nn.Module):
    """
    EEGNet implementation for 4-class inner speech classification.

    n_channels: number of EEG electrodes
    n_times:    number of timepoints per epoch
    n_classes:  number of output classes
    """

    def __init__(self, n_channels, n_times, n_classes=4):
        super().__init__()

        # Block 1: temporal convolution + depthwise spatial convolution
        # Temporal conv: learns frequency-selective filters along the time axis.
        # padding=(0, KERN_LENGTH//2) keeps time dimension the same length.
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, KERN_LENGTH),
                      padding=(0, KERN_LENGTH // 2), bias=False),
            nn.BatchNorm2d(F1),

            # Depthwise conv: one filter per input channel, across all electrodes.
            # groups=F1 means each temporal filter gets its own spatial filter.
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1),
                      groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),   # reduce time by 4×
            nn.Dropout(DROPOUT),
        )

        # Block 2: separable convolution
        # Separable conv = depthwise + pointwise. Efficient and regularising.
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16),
                      padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),   # reduce time by 8×
            nn.Dropout(DROPOUT),
        )

        # Compute flattened size dynamically — avoids hardcoding for different
        # input sizes (different sampling rates / epoch lengths)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out   = self.block2(self.block1(dummy))
            flat  = out.view(1, -1).shape[1]

        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)   # flatten
        return self.classifier(x)


def train_one_fold(model, X_train, y_train, X_val, y_val, device):
    """Train for EPOCHS_TRAIN epochs and return val predictions."""
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(EPOCHS_TRAIN):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    # Validate
    model.eval()
    with torch.no_grad():
        xv = torch.tensor(X_val, dtype=torch.float32).to(device)
        logits = model(xv)
        preds = logits.argmax(dim=1).cpu().numpy()
    return preds


def main():
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"Using device: {device}")

    # --- Load raw epochs ---
    print("Loading epochs...")
    epochs = mne.read_epochs(EPOCHS_FILE, verbose=False)
    epochs_eeg = epochs.copy().pick("eeg")

    X_raw = epochs_eeg.get_data(copy=True).astype(np.float32)  # (200, 136, 3073)
    inv   = {v: k for k, v in epochs_eeg.event_id.items()}
    lmap  = {"up": 0, "down": 1, "left": 2, "right": 3}
    y     = np.array([lmap[inv[c]] for c in epochs_eeg.events[:, 2]])

    # EEGNet expects (batch, 1, channels, times)
    X_raw = X_raw[:, np.newaxis, :, :]   # (200, 1, 136, 3073)

    # Normalise: zero-mean, unit-variance across time for each trial/channel.
    # Important: fit on training data only — we do this inside the CV loop.
    n_channels = X_raw.shape[2]
    n_times    = X_raw.shape[3]
    print(f"  Input shape: {X_raw.shape}")

    # --- Cross-validation ---
    print(f"\nRunning {N_FOLDS}-fold cross-validation ({EPOCHS_TRAIN} epochs/fold)...")
    cv     = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    y_pred = np.zeros(len(y), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_raw, y)):
        print(f"  Fold {fold+1}/{N_FOLDS}...", end=" ", flush=True)

        X_tr, X_val = X_raw[train_idx], X_raw[val_idx]
        y_tr, y_val = y[train_idx],     y[val_idx]

        # Normalise using training set statistics only
        mean = X_tr.mean(axis=(0, 3), keepdims=True)
        std  = X_tr.std(axis=(0, 3),  keepdims=True) + 1e-6
        X_tr  = (X_tr  - mean) / std
        X_val = (X_val - mean) / std

        model = EEGNet(n_channels=n_channels, n_times=n_times).to(device)
        preds = train_one_fold(model, X_tr, y_tr, X_val, y_val, device)
        y_pred[val_idx] = preds

        fold_acc = accuracy_score(y_val, preds)
        print(f"fold acc = {fold_acc*100:.1f}%")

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
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"EEGNet — {acc*100:.1f}% accuracy  (chance = 25%)")
    plt.tight_layout()
    plt.savefig(OUT_CM, dpi=150)
    plt.close()
    print(f"\nConfusion matrix saved to: {OUT_CM}")
    print("Done.")


if __name__ == "__main__":
    main()
