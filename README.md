# Dysarthria detection on TORGO

A machine learning course project at Cairo University, Faculty of Engineering. We detect dysarthria, a motor speech disorder, from short recordings, and test whether the model listens to the voice or to the recording conditions.

By Amgad Mohamed, Eyad Adel and Ahmad Reda (Team 6).

## What is here

| Folder | Contents |
|---|---|
| [phase2](phase2) | The baseline: 137 acoustic features, feature selection, SVM and Random Forest. Notebook and slides. |
| [phase3](phase3) | Our three changes to the method, a stricter evaluation, an ablation study and the analysis. Code, results, slides and report. |

Start with the [Phase 3 report](phase3/report/Phase%203%20Report%20-%20Dysarthria%20Detection%20on%20TORGO.pdf), or the shorter [analysis](phase3/ANALYSIS.md).

## Main findings

ROC-AUC of the SVM on the head microphone:

| Test | Phase 2 baseline | With our changes |
|---|---|---|
| Original Phase 2 split (most test people are also in training) | 0.851 | 0.939 |
| **New people only, 25 runs** | **0.689** | **0.658** |
| New people, with misleading background noise | 0.508 | 0.587 |

- Our changes did not improve detection on new people.
- The Phase 2 score was too optimistic, because the split separated recording sessions and not people.
- The background level of a recording, with no model at all, separates the two groups with an AUC of 0.81. Part of the baseline's score seems to come from the recording and not from the voice.

![Background level against the model's answer for each person](phase3/results/fig5_background.png)

## Running it

```bash
cd phase3
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py --quick
```

The first run downloads TORGO (1.4 GB) from [Kaggle](https://www.kaggle.com/datasets/pranaykoppula/torgo-audio). The recordings are not included in this repository. The extracted features are, so the full run can skip that step.

## References

1. F. Rudzicz, A. K. Namasivayam, T. Wolff. The TORGO database of acoustic and articulatory speech from speakers with dysarthria. *Language Resources and Evaluation* 46(4), 2012.
2. G. Schu, P. Janbakhshi, I. Kodrasi. On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches. *ICASSP 2023*. [arXiv:2211.08833](https://arxiv.org/abs/2211.08833)
