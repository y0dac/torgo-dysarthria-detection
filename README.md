# Dysarthria detection on TORGO

A machine learning course project at Cairo University, Faculty of Engineering. We detect dysarthria, a motor speech disorder, from short recordings, and test whether the model listens to the voice or to the recording conditions.

By Amgad Mohamed, Eyad Adel and Ahmad Reda (Team 6).

## What is here

| Folder | Contents |
|---|---|
| [phase2](phase2) | The baseline: 137 acoustic features, feature selection, SVM and Random Forest. Notebook and slides. |
| [phase3](phase3) | Our changes to the method, the final model, a stricter evaluation, a comparison with the paper's methods and the analysis. Code, results, slides and report. |

Start with the [Phase 3 report](phase3/report/Phase%203%20Report%20-%20Dysarthria%20Detection%20on%20TORGO.pdf), or the shorter [analysis](phase3/ANALYSIS.md).

## Main findings

The final model replaces the 137 hand-made features with WavLM, a pretrained speech model, and adds a noise-swapped copy of every training clip. All scores are for **people the model has never heard** (head microphone, 25 runs).

| | Phase 2 baseline | Paper's wav2vec2 method, rebuilt | **Final model** |
|---|---|---|---|
| Accuracy | 63.8% | 75.8% | 75.6% |
| ROC-AUC | 0.689 | 0.832 | **0.868** |
| ROC-AUC, misleading background noise | 0.508 | 0.576 | **0.821** |
| People classified correctly | 11 of 15 | 11 of 15 | 11 of 15 |

- **Clearly better than Phase 2:** the gain in ROC-AUC is +0.167 (95% interval +0.050 to +0.292).
- **Clearly harder to mislead with noise than the paper's method:** +0.298 (+0.120 to +0.452).
- **Not proven:** better detection than the paper's method on normal speech (+0.073, interval -0.071 to +0.239).
- The Phase 2 score of about 0.85 was too optimistic, because its split separated recording sessions and not people.
- The background level of a recording, with no model at all, separates the two groups with an AUC of 0.81. Part of the baseline's score seems to come from the recording and not from the voice.

There are only 15 people, and WavLM was chosen after it had already done well on them, so the result needs checking on new speakers. The [comparison notebook](phase3/Phase2_vs_Phase3_Comparison.ipynb) goes from Phase 2 to the final model step by step.

![Background level against the model's answer for each person](phase3/results/fig5_background.png)

## Running it

```bash
cd phase3
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py --quick
```

The first run downloads TORGO (1.4 GB) from [Kaggle](https://www.kaggle.com/datasets/pranaykoppula/torgo-audio). The recordings are not included in this repository. The Phase 2 features are, so `run_all.py` can skip that step. The steps for the final model are in the [Phase 3 README](phase3/README.md#final-model-wavlm--noise-swap).

## References

1. F. Rudzicz, A. K. Namasivayam, T. Wolff. The TORGO database of acoustic and articulatory speech from speakers with dysarthria. *Language Resources and Evaluation* 46(4), 2012.
2. G. Schu, P. Janbakhshi, I. Kodrasi. On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches. *ICASSP 2023*. [arXiv:2211.08833](https://arxiv.org/abs/2211.08833)
