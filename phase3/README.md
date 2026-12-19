# Phase 3: does our dysarthria model hear the voice or the room?

We improve the Phase 2 dysarthria detector and compare it with four methods rebuilt from Schu et al. (2023), always on people the models have never heard.

**Result:** our final model is clearly harder to mislead with background noise than the paper's strongest rebuilt method (gain +0.298, 95% interval +0.120 to +0.452). On normal speech its average is also higher, but that gain is not certain with 15 people (+0.073, interval −0.071 to +0.239).

| ROC-AUC unless noted, new people, 25 runs | Phase 2 | Paper's wav2vec2, rebuilt | **Final: WavLM + noise swap** |
|---|---|---|---|
| Normal speech | 0.689 | 0.832 | **0.868** |
| Misleading background noise | 0.508 | 0.576 | **0.821** |
| Raw silence (ideal 0.5) | 0.806 | **0.503** | 0.629 |
| People classified correctly | 11 of 15 | 11 of 15 | 11 of 15 |

**Against Phase 2**, the final model gains +0.167 in AUC on normal speech (interval +0.050 to +0.292, calculated after the main results), and accuracy goes from 63.8% to 75.6%. [Phase2_vs_Phase3_Comparison.ipynb](Phase2_vs_Phase3_Comparison.ipynb) shows the code changes and the result of each step. Its tables come from `score_phase2_vs_final.py`.

Full discussion: [ANALYSIS.md](ANALYSIS.md). Walk-through with figures: `Phase3_Results.ipynb`.

## First attempt: three changes to the Phase 2 model (SVM, head mic)

These did not raise the score on new people. The noise swap (S) was kept for the final model.

| Test | Phase 2 baseline | P+S+T |
|---|---|---|
| **New people, 25 runs, ROC-AUC (main result)** | **0.689 ± 0.157** | **0.658 ± 0.165** |
| New people, recall | 0.639 | 0.670 |
| New people, precision | 0.546 | 0.523 |
| New people, F1 | 0.544 | 0.544 |
| New people, accuracy | 0.638 | 0.603 |
| People classified correctly, leave one person out | 11 of 15 (73%) | 9 of 15 (60%) |
| Speech with wrong-class noise added, ROC-AUC | 0.508 | 0.587 |
| Original Phase 2 split, ROC-AUC | 0.851 | 0.939 |
| 8 other splits of the Phase 2 kind, mean ROC-AUC | 0.867 | 0.845 |

Schu et al. (2023) report 53–73% of people classified correctly from speech on TORGO, depending on the model. Their clips and speakers differ from ours, so compare roughly.

The last two rows mix the same people into train and test. They are here only to connect with Phase 2.

## The three changes

| | Change | Function | Say it in one sentence |
|---|---|---|---|
| **P** | Real noise profile | `denoise_with_real_noise` in `audio.py` | "We learn the noise from the clip's own silence; in Phase 2 the library ignored our noise sample." |
| **S** | Noise swap | `swap_noise` in `audio.py` | "We add noise from the opposite class to a copy of each training clip, so noise should stop being a clue." |
| **T** | Timing and voice features | `timing_features` in `features.py` | "We add 8 numbers about pauses, speed and voice clarity, which dysarthria affects directly." |

Model settings are the same as Phase 2 for these three changes, so nothing here comes from tuning.

## How to run

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py --quick    # small test run, about 3 minutes
.venv/bin/python run_all.py            # everything
```

- The first run downloads TORGO (1.4 GB).
- The full run takes about 2 hours 45 minutes on an Apple M4. Features are saved in `features/`; with them in place, about 1 hour 15 minutes.
- All random choices use fixed seeds.

## Code map: read it in this order

| File | Goes in | Comes out | Suggested owner |
|---|---|---|---|
| `src/data.py` | `.wav` files | Clip table and train/test splits | Amgad (data + P) |
| `src/audio.py` | One clip | Clean speech (**P**, **S** are here) | Amgad for P, Eyad for S |
| `src/features.py` | Clean speech | 137 + 8 numbers per clip (**T** is here) | Eyad (S + T) |
| `src/experiments.py` | Feature tables | Every prediction of every model | Ahmad (experiments + results) |
| `src/report.py` | Predictions | Tables and figures | Ahmad |
| `run_all.py` | | Runs the five stages in order | Everyone |

A **variant** is written with the letters that are switched on: `base`, `P`, `S`, `T`, `PS`, `PT`, `ST`, `PST`.

The `results/` folder holds `summary.csv` (mean and SD), `runs.csv` (every run), `auc_gains.csv` (gain with 95% interval), `leave_one_out.csv` (one row per person), `background.csv` and five figures.

## References

1. Rudzicz, Namasivayam, Wolff. The TORGO database. *Language Resources and Evaluation* 46(4), 2012.
2. Schu, Janbakhshi, Kodrasi. On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches. *ICASSP 2023*. [arXiv:2211.08833](https://arxiv.org/abs/2211.08833)

## Second improvement: pretrained speech model

Uses a pretrained speech recogniser (wav2vec2) in place of the 137 hand-made features. The design and pass marks were fixed first, in `SPEECH_MODEL_DESIGN.md`.

| File | What it does |
|---|---|
| `src/speech_model.py` | Turns each clip into W (a hidden layer) and C (five clarity scores) |
| `run_speech_features.py` | Extracts W and C for all clips (about 11 minutes on an M4) |
| `run_speech_model.py` | Trains and tests on the same folds as before |
| `score_speech_model.py` | Writes the `results/speech_model_*.csv` tables |

```bash
.venv/bin/pip install -r requirements_speech_model.txt
.venv/bin/python run_speech_features.py
.venv/bin/python run_speech_model.py
.venv/bin/python score_speech_model.py
```

On new people the AUC is 0.795, against 0.689 for Phase 2. The 95% interval of the gain (-0.039 to +0.227) includes zero, so it is promising and not certain. With misleading noise it is 0.687 against 0.508, which is a clear gain. It gets 11 of 15 people right, the same as Phase 2. The paper's wav2vec2 method, rebuilt on our clips, scores higher on normal speech (0.832), so this model is not our final one.

## Final model: WavLM + noise swap

| File | What it does | Suggested owner |
|---|---|---|
| `src/paper_methods.py` | Features for the paper's methods and for WavLM | Ahmad |
| `run_paper_methods.py` | Four of the paper's methods on our clips (about 70 minutes on an M4) | Ahmad |
| `run_final_model.py` | Paper's wav2vec2 and WavLM, each with and without the noise swap | Eyad |
| `score_paper_methods.py`, `score_final_model.py` | Write the matching tables in `results/` | Ahmad |

```bash
.venv/bin/python run_paper_methods.py && .venv/bin/python score_paper_methods.py
.venv/bin/python run_final_model.py && .venv/bin/python score_final_model.py
```

`score_final_model.py` also writes `final_model_pooled_loo.csv`, an extra check added after the main results: leave one person out, with all clips pooled into one AUC. The paper's method gets 0.739 and the final model 0.833. The interval of that gain (−0.063 to +0.272) includes zero, so better detection on normal speech is still not proven.

Run `run_all.py` and `run_speech_features.py` first, because these scripts reuse their clip lists and noise donors.
