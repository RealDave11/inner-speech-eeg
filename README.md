# Inner Speech EEG Decoding
### A reproducible classification pipeline on the Nieto et al. (2022) dataset

---

## What this is

This project builds a complete pipeline for decoding inner speech from EEG —
classifying which of four words (up / down / left / right) a person was silently
imagining, using only their brain activity.

It is a portfolio piece accompanying a PhD application, built to demonstrate:
- Hands-on competence with EEG data, MNE-Python, and BIDS-format datasets
- A principled approach to modelling on small, noisy neural data
- Honest scientific communication — reporting results relative to chance, not
  optimising for impressive numbers
- A grounded understanding of where the field is and where it needs to go

---

## Dataset

**Nieto et al. (2022) — "Thinking Out Loud"**
OpenNeuro accession: [ds003626](https://openneuro.org/datasets/ds003626)

- 10 healthy adult participants
- 136-channel EEG (BioSemi ActiveTwo, 128 scalp + 8 external electrodes)
- 1024 Hz sampling rate
- 3 sessions per participant, ~30 minutes each
- 4 inner-speech classes: **up / down / left / right** (directional words imagined silently)
- 50 trials per class per session → 200 trials/session, 600 trials/participant

Participants saw a word on screen and imagined saying it silently — no speech,
no movement. The only signal is the brain's internal language processing.

This project uses **one participant, one session** (200 trials) to keep scope
manageable and results interpretable.

---

## Pipeline

```
download.py     →  fetch sub-01 from OpenNeuro (~500 MB)
preprocess.py   →  filter (0.5–40 Hz), epoch (-0.5 to +2.5 s), baseline correct
features.py     →  band-power features: 5 bands × 136 channels = 680 features/trial
train_baseline.py  →  LDA classifier, 5-fold cross-validation
train_deep.py      →  EEGNet CNN, operating on raw epochs
```

Each script is self-contained and can be run independently after its inputs exist.

### Preprocessing choices

| Step | Choice | Reason |
|------|--------|--------|
| Bandpass filter | 0.5–40 Hz | Removes DC drift (below) and muscle artefacts (above) |
| Epoch window | −0.5 to +2.5 s | Captures full inner-speech window with pre-stimulus baseline |
| Baseline correction | subtract mean of −0.5 to 0 s | Removes slow drift differences between trials |
| Channel selection | all 136 EEG channels | External electrodes typed as EEG by BioSemi — retained |

### Frequency bands

Band-power features use five physiologically motivated frequency bands:

| Band | Range | Cognitive role |
|------|-------|----------------|
| Delta | 0.5–4 Hz | Broad synchrony; effort |
| Theta | 4–8 Hz | Language, working memory, rumination — most relevant here |
| Alpha | 8–13 Hz | Suppresses over active regions — look for decreases |
| Beta | 13–30 Hz | Motor readiness; suppresses during imagined articulation |
| Gamma | 30–40 Hz | Local cortical computation; auditory imagery |

Note: band boundaries are convention, not hard boundaries. There is active
debate in the literature about optimal frequency resolution and individual
differences in band peaks.

---

## Results

All results use **stratified 5-fold cross-validation**. Every trial is predicted
exactly once on data the model never saw during training. Chance level is **25%**.

| Model | Accuracy | vs. Chance |
|-------|----------|------------|
| LDA (band-power features) | 23.0% | −2.0 pp |
| EEGNet (raw epochs) | — | — |

### How to read these numbers

23% is not significantly different from 25% chance. With 200 trials and a
95% confidence interval of roughly ±6–7 percentage points, values between ~18%
and ~32% are all consistent with chance performance.

**This is expected, not a failure.** Published results on this exact dataset,
with similar within-subject single-session setups, typically range from 28–40%
for the best-performing models. The Nieto et al. paper itself reports modest
accuracies and frames the problem as genuinely hard.

Inner speech decoding is difficult because:
1. The signal is weak — no muscle movement, no acoustic output
2. Data is scarce — 200 trials is tiny for a deep model
3. High individual variability — brain patterns differ substantially between people
4. The task is cued, not spontaneous — the paradigm is cleaner than real inner
   speech but also more artificial

---

## Limitations

**Single subject, single session.** Results may not generalise. Cross-subject
decoding on this dataset is considerably harder and not attempted here.

**No artefact rejection.** A production pipeline would remove trials
contaminated by eye movements (EOG), muscle noise, and electrode drift.
This is a known gap.

**Band-power is a coarse representation.** We collapse the full temporal
signal into 5 summary numbers per channel. Richer features (e.g. inter-channel
coherence, time-frequency representations) may perform better.

**EEGNet with 200 trials is borderline.** The architecture was designed for
small datasets, but 200 trials is at the lower end of what it can reliably
learn from.

---

## Where this goes: a proposed research direction

The core bottleneck is labelled data. Inner speech trials are expensive to collect
— participants tire quickly, labelling requires synchronised stimulus delivery,
and data quality varies. 200 trials per session is a hard ceiling for most
paradigms.

In NLP and speech processing, this problem was solved by **self-supervised
pretraining**: train a large model on vast amounts of unlabelled data to learn
general representations, then fine-tune on a small labelled dataset. BERT, wav2vec,
and HuBERT all follow this pattern. The results were transformative.

**EEG has not had its BERT moment yet.**

Existing attempts — BENDR (Kostas et al., 2021), LaBraM (Jiang et al., 2023),
BIOT (Yang et al., 2023) — demonstrate the concept works, but the field lacks:
- A widely adopted, well-validated foundation model for cognitive EEG
- Methods to handle the channel mismatch problem across recording systems
- Pretraining corpora specifically suited to language and cognitive paradigms
  (most available EEG data is clinical — seizure detection, sleep staging)

**A proposed PhD contribution:** develop a foundation model for cognitive EEG,
pretrained on large public datasets (e.g. TUEG, PhysioNet) with an architecture
designed to handle variable electrode configurations, then evaluated on downstream
tasks including inner speech decoding, working memory, and language processing.

This sits at the intersection of:
- Deep representation learning (self-supervised pretraining)
- Cognitive neuroscience (inner speech, language, rumination)
- Clinical application (monitoring of ruminative thought in anxiety/depression)

The connection to clinical populations is particularly compelling: if a pretrained
EEG model can decode inner speech reliably enough, it opens a path toward
passive monitoring of the involuntary, distressed inner monologue characteristic
of rumination in anxiety and depression — without requiring participants to report
their thoughts explicitly.

---

## Reproducing this project

```bash
# 1. Set up environment (Python 3.11 required)
bash setup.sh
source .venv/bin/activate

# 2. Download data (sub-01 only, ~500 MB)
python src/download.py

# 3. Preprocess
python src/preprocess.py

# 4. Extract features
python src/features.py

# 5. Baseline classifier
python src/train_baseline.py

# 6. Deep model
python src/train_deep.py
```

---

## Dependencies

See `requirements.txt`. Key packages: MNE 1.7.1, PyTorch 2.3.1, scikit-learn 1.5.1.

---

## References

Nieto, N., Peterson, V., Rufiner, H. L., Kamienkowski, J. E., & Spies, R. (2022).
Thinking out loud, an open-access EEG-based BCI dataset for inner speech recognition.
*Scientific Data*, 9, 52. https://doi.org/10.1038/s41597-022-01147-2

Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., &
Lance, B. J. (2018). EEGNet: A compact convolutional neural network for EEG-based
brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.

Kostas, D., Aroca-Ouellette, S., & Bhatt, U. (2021). BENDR: Using transformers
and a contrastive self-supervised learning task to learn from massive amounts of EEG data.
*Frontiers in Human Neuroscience*, 15.

Jiang, W., et al. (2023). Large Brain Model for Learning Generic Representations
with Tremendous EEG Data in BCI. *ICLR 2024*.
