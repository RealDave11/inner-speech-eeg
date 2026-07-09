"""
Load one session's raw .bdf file and print basic info.
Helps us understand channels, sampling rate, and event structure.

Usage:
    python src/explore.py
"""

import mne
from pathlib import Path

BDF_FILE = Path("data/sub-01/ses-01/eeg/sub-01_ses-01_task-innerspeech_eeg.bdf")


def main():
    print("Loading raw EEG file...")
    raw = mne.io.read_raw_bdf(BDF_FILE, preload=False, verbose=False)

    print(f"\n--- Basic Info ---")
    print(f"Sampling rate:   {raw.info['sfreq']} Hz")
    print(f"Duration:        {raw.times[-1]:.1f} seconds ({raw.times[-1]/60:.1f} min)")
    print(f"Total channels:  {len(raw.ch_names)}")

    print(f"\n--- Channel types ---")
    type_counts = {}
    for ch in raw.info['chs']:
        t = mne.channel_type(raw.info, raw.ch_names.index(ch['ch_name']))
        type_counts[t] = type_counts.get(t, 0) + 1
    for t, n in type_counts.items():
        print(f"  {t}: {n}")

    print(f"\n--- First 10 channel names ---")
    print(raw.ch_names[:10])

    print(f"\n--- Events (from STIM channel) ---")
    import numpy as np
    events = mne.find_events(raw, stim_channel='Status', verbose=False)
    print(f"Total events found: {len(events)}")

    if len(events) > 0:
        unique, counts = np.unique(events[:, 2], return_counts=True)
        print(f"\n--- Event counts ---")
        for u, c in zip(unique, counts):
            print(f"  Event code {u}: {c} occurrences")

        print(f"\n--- First 5 events (sample, prev, code) ---")
        print(events[:5])


if __name__ == "__main__":
    main()
