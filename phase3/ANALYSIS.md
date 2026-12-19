# Analysis: what happened and why

## The short version

| ROC-AUC unless noted, new people, 25 runs | Phase 2 | Paper's wav2vec2, rebuilt | **Final: WavLM + noise swap** |
|---|---|---|---|
| Normal speech | 0.689 | 0.832 | **0.868** |
| Misleading background noise | 0.508 | 0.576 | **0.821** |
| Raw silence (ideal 0.5) | 0.806 | **0.503** | 0.629 |
| People classified correctly | 11 of 15 | 11 of 15 | 11 of 15 |

- **What improved over the paper:** resistance to misleading background noise. The gain over its strongest rebuilt method is +0.298 AUC, 95% interval +0.120 to +0.452.
- **What is not proven:** better detection on normal speech (+0.073, interval −0.071 to +0.239) and more people right (11 of 15 for both).
- **Where the paper's method is better:** on raw silence it is at chance, as it should be. Ours still picks up some recording clues.

Sections 1 to 7 cover the first attempt (P, S, T on the Phase 2 model). Sections 8 and 9 cover the later models.

## 1. Weak points of Phase 2

1. **The test voices were not new.** Phase 2 grouped clips by *session*, not by *person*. 5 of the 6 test sessions belong to people who were also in training. With truly new people, the baseline's AUC drops from 0.851 to 0.689.
2. **The denoiser ignored our noise sample.** With `stationary=False`, the library does not use `y_noise`.
3. **The silence test was too easy to pass.** It found usable silence in 55% of dysarthric clips but only 7% of control clips, and most of those came from one person. Given raw silence from all 15 people, the baseline SVM reaches AUC 0.806, *higher* than its 0.689 on speech.

## 2. Did the first attempt work?

**Not for accuracy.** On new people the AUC goes from 0.689 to 0.658. Redrawing the 15 people 2,000 times gives a change of −0.03, with a 95% interval from −0.12 to +0.05. We cannot claim a gain or a loss.

**Maybe for noise robustness.** When we add background noise from the wrong class to the test clips, the baseline falls to chance (0.508) and the improved model keeps 0.587. The gain is +0.09, with an interval from −0.003 to +0.16, so this is promising but not proven.

**Not for silence.** Both models still guess the label from cleaned silence about equally well (0.671 and 0.676; ideal is 0.5).

## 3. Which change did what? (ablation)

ROC-AUC, SVM, new people, mean of 25 runs:

| Variant | Normal speech | Speech + wrong-class noise |
|---|---|---|
| Baseline | 0.689 | 0.508 |
| P | 0.700 | 0.491 |
| T | 0.693 | 0.522 |
| P + T | 0.690 | 0.489 |
| S | 0.624 | 0.592 |
| P + S | 0.662 | 0.578 |
| S + T | 0.638 | 0.614 |
| P + S + T | 0.658 | 0.587 |

- **P and T change almost nothing** (about 0.01 at most on normal speech).
- **S drives both effects.** Every variant with S is better on misleading noise and worse on normal speech.

## 4. Why: the recording gives away the label

We measured one number per clip: how quiet its background is. No machine learning.

- **That number alone separates the classes with AUC 0.81 per clip**, better than our SVM on new people (0.69).
- Dysarthric recordings are mostly cleaner, control recordings mostly noisier.
- The model's mistakes follow the same pattern (`fig5_background.png`). MC04, the control with the cleanest recordings, is called dysarthric in almost every clip. F03, the dysarthric person with the noisiest recordings, is mostly called control.

**Our explanation:** in TORGO, part of the baseline's score comes from the recording, not the voice. The noise swap weakens that shortcut, so the score on normal clips drops while the score on misleading clips rises. The experiments fit this explanation but do not prove it.

**Why P did not fix it:** training and testing on silence alone gives AUC 0.71 on raw silence, 0.75 after the Phase 2 denoising and 0.73 after ours. Denoising lowers the noise but leaves a trace that still differs between the groups.

This agrees with the main warning of Schu et al. One difference: they measured *dysarthric* TORGO recordings as noisier, while our head-mic clips show the opposite. They used other clips and another noise measure.

## 5. The 0.939 is not our result

On the original Phase 2 split the improved model reaches AUC 0.939, against 0.851. We do not claim this as a gain:

- most test people are also in training, and
- on 8 other splits of the same kind, the baseline is slightly better on average (0.867 against 0.845), and the improved model wins only 3 of 8.

It shows how misleading one lucky split can be.

## 6. Trade-offs

- **Training time:** about 2 times longer with S (306 s against 143 s per run, with 10 runs in parallel), because the training set nearly doubles.
- **Feature extraction:** one more pass over the data for the noise-swapped clips (12 to 30 minutes).
- **Complexity:** three extra functions. P and T could be dropped with almost no change in the results.

## 7. Limitations

- **Only 15 people.** Results swing a lot between folds (SD about 0.16). The 25 runs reuse the same 15 people, so they are not 25 independent experiments.
- **The background measure is not pure.** Slow speech with long pauses also makes the quietest part of a clip quieter, so part of the 0.81 may come from the voice.
- **Trimming still treats the classes differently.** We kept the Phase 2 trimming so that the comparison stays fair.
- **Feature selection** uses cross-validation that is not grouped by person, as in Phase 2. It only sees training data.
- **Checks added later.** The wrong-class noise test was added before we saw any results. The background analysis and the 8 other splits were added after, to explain them.
- **Scope:** one dataset, English, head mic only.

## 8. Comparing with the paper on the same clips

We rebuilt four of the seven methods in Schu et al. The frozen wav2vec2 method was the strongest (0.832 on normal speech). Our first pretrained model (wav2vec2 recogniser features plus clarity scores) reached 0.795, so it did not beat the paper.

Under misleading noise the paper's methods drop: wav2vec2 from 0.832 to 0.576, openSMILE from 0.745 to 0.615.

## 9. The final model

WavLM features, four layers averaged, trained with noise-swapped copies. We fixed three claims before scoring. One passed (harder to mislead) and two did not (better detection, at least 12 of 15 people).

| AUC | Normal speech | Misleading noise |
|---|---|---|
| Paper's wav2vec2 | 0.832 | 0.576 |
| Paper's wav2vec2 + noise swap | 0.827 | 0.613 |
| WavLM | 0.875 | 0.719 |
| **WavLM + noise swap** | **0.868** | **0.821** |

- **Clearly better than Phase 2.** On the same clips and folds the AUC rises from 0.689 to 0.868 (+0.167 when clips are averaged over the seeds, interval +0.050 to +0.292, calculated after the main results). Accuracy rises from 63.8% to 75.6%, where always answering "control" gives 62.1%. The largest rise comes with the WavLM features. Step by step: `Phase2_vs_Phase3_Comparison.ipynb`.
- **Both parts help.** WavLM alone beats the paper's method under misleading noise, and the swap adds +0.149 (interval +0.049 to +0.247).
- **The test favours us to some degree**, because we train on clips mixed in the same way, though with different people. WavLM without the swap also improves, so that is not the whole story.
- **Same four errors as the paper's method:** MC04 is called dysarthric, and F03, F04 and M03 are called control.
- **Not an independent test.** WavLM was chosen because it had already done well on these 15 people in a separate notebook.
- **A second check, added later:** leave one person out with all clips pooled into one AUC, the measure used in the separate WavLM notebook. The paper's method gets 0.739 and our final model 0.833. The gain of +0.094 (interval −0.063 to +0.272) is still not certain. The notebook gets 0.786 when its WavLM layer is chosen on training people only. These numbers cannot be set beside the table above, which averages 25 runs.
- **Our choices where the paper gives no detail:** wav2vec2-base, last layer, 20 epochs. Its three heavier networks were not rebuilt.

## 10. What we would do next

1. Record both groups in the same room with the same equipment. No processing step can fully replace that.
2. Test on a second dataset, to see whether the model learned dysarthria or TORGO.
3. Report the silence and wrong-noise tests next to accuracy every time.
