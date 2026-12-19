# Phase 3: does our dysarthria model hear the voice or the room?

We take the Phase 2 method (137 acoustic features, feature selection, SVM and Random Forest on TORGO), add three changes meant to stop it relying on recording noise, and compare both versions on people they have never heard.

**Result: no gain in accuracy on new people.** The tests show why: in TORGO, how clean a recording is gives away the label, and our three changes did not remove that.

Full discussion: [ANALYSIS.md](ANALYSIS.md). Walk-through with figures: `Phase3_Results.ipynb`.

## Results (SVM, head mic)

| Test | Phase 2 baseline | Improved (P+S+T) |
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

## What we changed

| | Change | Function | Say it in one sentence |
|---|---|---|---|
| **P** | Real noise profile | `denoise_with_real_noise` in `audio.py` | "We learn the noise from the clip's own silence; in Phase 2 the library ignored our noise sample." |
| **S** | Noise swap | `swap_noise` in `audio.py` | "We add noise from the opposite class to a copy of each training clip, so noise should stop being a clue." |
| **T** | Timing and voice features | `timing_features` in `features.py` | "We add 8 numbers about pauses, speed and voice clarity, which dysarthria affects directly." |

Model settings are the same as Phase 2 everywhere, so nothing here comes from tuning.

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
