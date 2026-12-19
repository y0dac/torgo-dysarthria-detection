# Dysarthric Speech Detection on TORGO

Classical machine learning that tells **dysarthric** speech apart from **healthy (control)** speech, using acoustic features from the TORGO database. Models are always tested on **speakers they have never heard**.

**Team:** Amgad Mohamed, Eyad Adel, Ahmad Reda
**Notebook:** `torgo_phase2.ipynb`

> **Note from Phase 3:** the split below keeps recording *sessions* apart, not *people*. Five of the six head-mic test sessions belong to people who are also in training, so these scores are too optimistic. The silence test here also covered few control speakers. See [phase3](../phase3) for the corrected evaluation.

The audio players were removed from the notebook so that the repository does not redistribute TORGO recordings.

---

## Results at a glance

| Track | Model | Accuracy | Dysarthric recall | Dysarthric precision | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **A: head mic** | **SVM (RBF)** | **0.711** | **0.909** | **0.589** | **0.715** | **0.849** |
| A: head mic | Random Forest | 0.650 | 0.787 | 0.542 | 0.642 | 0.703 |
| B: array mic | SVM (RBF) | 0.724 | 0.369 | 0.278 | 0.317 | 0.599 |
| B: array mic | Random Forest | 0.725 | 0.390 | 0.286 | 0.330 | 0.621 |

- **Best model: SVM on the head-mounted mic.** It catches **498 of 548** dysarthric test clips (91% recall). Average precision is 0.782.
- **The array mic is much harder.** It sits far from the speaker and picks up the room, so AUC stays around 0.60.
- **Integrity check, silence test.** On 232 silence-only segments, the models score close to chance (SVM 0.569, RF 0.491). They are not just recognising the microphone or the room.

---

## Dataset

- **TORGO** (Rudzicz et al., 2012): speech from speakers with dysarthria (cerebral palsy or ALS) and from control speakers.
- **Source:** Kaggle dataset [`pranaykoppula/torgo-audio`](https://www.kaggle.com/datasets/pranaykoppula/torgo-audio), downloaded in the notebook with `kagglehub`.
- **Size:** 17,633 `.wav` files at 16 kHz.
  - By class: 11,455 control, 6,178 dysarthric.
  - By mic: 8,218 head-mic, 9,415 array-mic.
  - 30 speaker-session IDs.
- **Labels come from the folder names:** `F_Dys`/`M_Dys` = 1 (dysarthric), `F_Con`/`M_Con` = 0 (control).

---

## Pipeline

```
raw .wav → preprocessing → 137 features → speaker-independent split → RFECV selection → SVM / Random Forest → evaluation + silence test
```

1. **Preprocessing** (§3), one setting per mic:
   - Trim silence (`top_db` 35 head / 25 array).
   - Normalise the amplitude.
   - Reduce noise with `noisereduce`, then a Wiener filter.

   The denoising follows the recording-bias findings of Schu et al. (ICASSP 2023).
2. **Feature extraction** (§4–5): **137 features per clip**, up from a 26-feature MFCC baseline. Each is a per-frame measurement summarised by its mean and standard deviation.

   | Group | Count | Group | Count |
   |---|---|---|---|
   | MFCC | 26 | Spectral contrast (7 bands) | 14 |
   | Delta-MFCC | 26 | Chroma (12) | 24 |
   | Delta-delta MFCC | 26 | Pitch (F0 mean, std, range, unvoiced ratio) | 4 |
   | Zero-crossing rate, RMS energy | 4 | Jitter & shimmer (Praat via parselmouth) | 5 |
   | Spectral centroid, bandwidth, rolloff | 6 | Speech-rate proxy (voiced/unvoiced ratio) | 2 |

   62 clips (0.35%) were skipped because they were too short after trimming, leaving 17,571.
3. **Exploration** (§5a):
   - Distributions per class.
   - A correlation heatmap.
   - ANOVA F-scores. The top feature is the variation in RMS loudness (F = 2,603).
4. **Speaker-independent split** (§6):
   - `GroupShuffleSplit` with an 80/20 split, grouped by `speaker_id`, done separately for each mic.
   - An `assert` checks that no speaker-session appears in both train and test.
   - Head mic: 6,811 train / 1,373 test clips.
   - Array mic: 6,419 train / 2,968 test clips.
5. **Feature selection** (§7): `RFECV` with a 50-tree Random Forest.
   - Settings: `step=10`, 3-fold stratified cross-validation, scored on F1.
   - Fitted on training data only.
   - Keeps **77 features (head)** and **37 features (array)**.
6. **Models** (§8):
   - **SVM:** RBF kernel, inside a `Pipeline` with `StandardScaler`, using `class_weight="balanced"`.
   - **Random Forest:** 500 trees, `class_weight="balanced"`.
7. **Evaluation** (§9): accuracy, dysarthric recall/precision/F1, ROC-AUC, confusion matrices, ROC and precision-recall curves, a radar chart and a heatmap.
8. **Integrity validation** (§10): the trained models are run on the **silence-only** parts of test clips. Scores near 50% show they learned speech, not recording conditions.

---

## How to run

**Environment:** Python 3.12. The notebook was run on Google Colab and Kaggle; a GPU is not needed.

```bash
pip install librosa soundfile noisereduce praat-parselmouth scikit-learn pandas numpy scipy matplotlib seaborn joblib kagglehub
```

1. Open the notebook in Colab, Kaggle or Jupyter.
2. Run the cells in order. Cell 5 downloads the dataset with `kagglehub`, which may ask for Kaggle credentials outside Kaggle and Colab.
3. **The full feature extraction (cell 39) takes several hours.** It saves `torgo_advanced_features.csv`. On later runs you can load that CSV into `features_df` and skip the extraction.

**Note on cell 84 (silence test):** it uses `head_test_idx` and `array_test_idx`, which no earlier cell defines (the split function returns the data, not the indices). Before running §10, recreate them with the same `GroupShuffleSplit(test_size=0.2, random_state=42)` grouped by `speaker_id`, or take the test speakers directly from the split.

---

## Outputs

| File | Contents |
|---|---|
| `torgo_advanced_features.csv` | 17,571 × 143 table: 137 features + file path, speaker, gender, mic, label, group |
| `selected_features_head.pkl`, `selected_features_array.pkl` | Feature names kept by RFECV |
| `array_track_final_data.pkl` | Train/test data for the array track after selection |
| `model_comparison_final.csv` | The results table above |
| `fig1_…png` – `fig18_…png` | All figures: dataset, preprocessing, features, split, RFECV, results |

---

## Limitations and next steps

- **Speaker-sessions, not people.** `speaker_id` comes from the folder name (for example `F03S02`), so it marks a speaker-session. The same person recorded in two sessions could, in principle, appear in both train and test. Next step: group by the person part of the ID.
- **Clip-level results.** Scores are per clip, while Schu et al. report per speaker using a majority vote, so the two are not directly comparable.
- **Few test speakers.** Only 6 speaker-sessions are in each test set, so the results can vary with the split. Leave-one-speaker-out cross-validation would give a steadier estimate.
- **No hyperparameter tuning.** The SVM uses the defaults (`C=1`, `gamma="scale"`). A grid search grouped by speaker is planned.
- **RFECV folds** are stratified but not grouped by speaker. `GroupKFold` would be stricter.

---

## References

1. F. Rudzicz, A. K. Namasivayam, T. Wolff. "The TORGO database of acoustic and articulatory speech from speakers with dysarthria." *Language Resources and Evaluation*, 46(4), 2012.
2. G. Schu, P. Janbakhshi, I. Kodrasi. "On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches." *ICASSP 2023*. [arXiv:2211.08833](https://arxiv.org/abs/2211.08833)
3. Libraries: librosa, noisereduce, Praat/parselmouth, scikit-learn.
