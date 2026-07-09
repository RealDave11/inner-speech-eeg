"""
Preprocessing pipeline for the inner-speech EEG dataset.

Steps:
  1. Load raw .bdf (BioSemi format)
  2. Keep only the 128 EEG channels — drop external electrodes
  3. Bandpass filter 0.5–40 Hz
  4. Find trial onsets from the STIM channel (event codes 31–34)
  5. Epoch: -0.5 s to +2.5 s around each trial onset
  6. Baseline correct: subtract mean of the pre-stimulus window (-0.5 to 0 s)
  7. Save epochs to disk as a .fif file

Usage:
    python src/preprocess.py
"""

import mne
import numpy as np
from pathlib import Path

# --- Paths ---
BDF_FILE  = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_task-innerspeech_eeg.bdf")
OUT_FILE  = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_epochs-epo.fif")

# --- Parameters ---
# Bandpass: 0.5 Hz removes slow drifts; 40 Hz removes muscle noise and
# stays well below the 512 Hz Nyquist after we could later downsample.
L_FREQ, H_FREQ = 0.5, 40.0

# Epoch window relative to trial onset (seconds).
# -0.5 s pre-stimulus gives us a baseline; +2.5 s covers the inner-speech window.
TMIN, TMAX = -0.5, 2.5

# Baseline: use the pre-stimulus period to zero-mean each epoch.
BASELINE = (-0.5, 0.0)

# Event codes for the four inner-speech classes (from the STIM channel).
EVENT_ID = {
    "up":    31,
    "down":  32,
    "left":  33,
    "right": 34,
}


def main():
    # --- 1. Load raw data ---
    print("Loading raw EEG...")
    raw = mne.io.read_raw_bdf(BDF_FILE, preload=True, verbose=False)
    print(f"  {len(raw.ch_names)} channels, {raw.info['sfreq']} Hz, "
          f"{raw.times[-1]:.1f} s duration")

    # --- 2. Keep only EEG channels ---
    # The dataset has 128 EEG + 8 external (EOG, EMG, etc.) + 1 STIM channel.
    # We pick EEG channels by type; MNE auto-detects them from the BioSemi header.
    raw.pick(["eeg", "stim"])
    print(f"  After channel selection: {len(raw.ch_names)} channels")

    # --- 3. Bandpass filter ---
    # FIR filter (MNE default). This shapes the frequency content we care about.
    # Lower cutoff 0.5 Hz: removes DC offset and very slow drifts.
    # Upper cutoff 40 Hz: removes high-frequency muscle artefacts.
    print("Filtering 0.5–40 Hz...")
    raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose=False)

    # --- 4. Find events from STIM channel ---
    print("Finding events...")
    events = mne.find_events(raw, stim_channel="Status", verbose=False)

    # Keep only inner-speech events (31–34); there are other codes in the file.
    inner_speech_codes = list(EVENT_ID.values())
    mask = np.isin(events[:, 2], inner_speech_codes)
    events = events[mask]
    print(f"  Found {len(events)} inner-speech trials")

    counts = {name: np.sum(events[:, 2] == code)
              for name, code in EVENT_ID.items()}
    print(f"  Per class: {counts}")

    # --- 5. Epoch ---
    # Cut the continuous EEG into fixed-length segments locked to trial onset.
    print("Epoching...")
    epochs = mne.Epochs(
        raw, events, event_id=EVENT_ID,
        tmin=TMIN, tmax=TMAX,
        baseline=BASELINE,   # step 6: baseline correction applied here
        preload=True,
        verbose=False,
    )
    print(f"  Epochs shape: {epochs.get_data().shape}  "
          f"(trials × channels × timepoints)")

    # --- 7. Save ---
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(OUT_FILE, overwrite=True, verbose=False)
    print(f"\nSaved epochs to: {OUT_FILE}")
    print("Done.")


if __name__ == "__main__":
    main()
