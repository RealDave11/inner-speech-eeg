"""
Feature extraction: band-power per channel.

For each trial and each EEG channel, we compute the average power in five
frequency bands using Welch's method (a standard spectral estimator).

Output shape: (n_trials, n_channels * n_bands)
  = (200, 136 * 5) = (200, 680) for session 1

The result is saved as a numpy .npz file containing:
  X  — feature matrix  (n_trials, n_features)
  y  — integer labels  (n_trials,)  0=up 1=down 2=left 3=right

Usage:
    python src/features.py
"""

import numpy as np
import mne
from scipy.signal import welch
from pathlib import Path

# --- Paths ---
EPOCHS_FILE  = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_epochs-epo.fif")
OUT_FILE     = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_features.npz")

# --- Frequency bands ---
# Each tuple is (low_hz, high_hz). These are the standard neuroscience bands.
BANDS = {
    "delta": (0.5, 4),
    "theta": (4,   8),
    "alpha": (8,  13),
    "beta":  (13, 30),
    "gamma": (30, 40),
}

# Label mapping: event name → integer
LABEL_MAP = {"up": 0, "down": 1, "left": 2, "right": 3}


def band_power(signal, sfreq, low, high):
    """
    Compute average power in [low, high] Hz for a 1-D signal.

    Uses Welch's method: splits the signal into overlapping windows,
    computes FFT on each, and averages. More stable than a single FFT
    on the whole epoch.
    """
    # nperseg controls frequency resolution: larger = finer resolution.
    # 256 samples at 1024 Hz gives 4 Hz resolution — sufficient for our bands.
    freqs, psd = welch(signal, fs=sfreq, nperseg=256)
    # Find which frequency bins fall inside our band
    idx = np.logical_and(freqs >= low, freqs <= high)
    # Average power across those bins (in units of µV²/Hz)
    return np.mean(psd[idx])


def extract_features(epochs):
    """
    For every trial and every channel, compute power in each band.
    Returns X (n_trials, n_channels * n_bands) and y (n_trials,).
    """
    # Drop the STIM channel — it's not EEG
    epochs_eeg = epochs.copy().pick("eeg")

    data   = epochs_eeg.get_data()          # (n_trials, n_channels, n_times)
    sfreq  = epochs_eeg.info["sfreq"]
    n_trials, n_channels, _ = data.shape
    n_bands = len(BANDS)

    X = np.zeros((n_trials, n_channels * n_bands))

    band_list = list(BANDS.values())

    for t in range(n_trials):
        for c in range(n_channels):
            signal = data[t, c, :]
            for b, (low, high) in enumerate(band_list):
                feat_idx = c * n_bands + b
                X[t, feat_idx] = band_power(signal, sfreq, low, high)

    # Build label vector from epoch metadata
    y = np.array([LABEL_MAP[name] for name in epochs_eeg.events_id_to_name()])

    return X, y


def epochs_id_to_name(epochs):
    """Return a list of class names in trial order."""
    inv = {v: k for k, v in epochs.event_id.items()}
    return [inv[code] for code in epochs.events[:, 2]]


def main():
    print("Loading epochs...")
    epochs = mne.read_epochs(EPOCHS_FILE, verbose=False)
    print(f"  {len(epochs)} trials, {len(epochs.ch_names)} channels")

    print("Extracting band-power features...")
    # Drop stim channel before feature extraction
    epochs_eeg = epochs.copy().pick("eeg")
    data   = epochs_eeg.get_data()
    sfreq  = epochs_eeg.info["sfreq"]
    n_trials, n_channels, _ = data.shape
    n_bands = len(BANDS)

    X = np.zeros((n_trials, n_channels * n_bands))
    band_list = list(BANDS.values())

    for t in range(n_trials):
        if t % 50 == 0:
            print(f"  Trial {t}/{n_trials}...")
        for c in range(n_channels):
            signal = data[t, c, :]
            for b, (low, high) in enumerate(band_list):
                feat_idx = c * n_bands + b
                X[t, feat_idx] = band_power(signal, sfreq, low, high)

    # Labels
    inv = {v: k for k, v in epochs_eeg.event_id.items()}
    y = np.array([LABEL_MAP[inv[code]] for code in epochs_eeg.events[:, 2]])

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"  = {n_trials} trials × ({n_channels} channels × {n_bands} bands)")
    print(f"Label distribution: { {name: int(np.sum(y==i)) for i,name in enumerate(['up','down','left','right'])} }")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_FILE, X=X, y=y)
    print(f"\nSaved features to: {OUT_FILE}")
    print("Done.")


if __name__ == "__main__":
    main()
