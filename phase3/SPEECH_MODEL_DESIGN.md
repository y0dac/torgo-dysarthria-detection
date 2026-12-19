# Second improvement: pretrained speech model (design fixed before seeing scores)

**Main model (WC):** wav2vec2-base-960h, frozen. One hidden layer averaged over time (W) plus
five clarity scores from its letter probabilities (C), noise-swapped training copies,
logistic regression, every person weighted equally within balanced classes.

- Layer (3, 6, 9, 12) and regularisation (0.0001, 0.001, 0.01) are chosen inside the training people only.
- Input: trimmed speech, no denoising. Decision threshold 0.5.
- Same folds, seeds and test sets as the earlier experiments.

**Counts as an improvement over Phase 2 if:** the 95% interval of the AUC gain on new people is above 0.
**Counts as beating the paper's best speech result if:** leave-one-person-out gets at least 12 of 15 people right (80%, against 73.3%).

**Also reported, whatever they show:** W alone, C alone, and the Phase 2 features with the new classifier (B),
misleading noise, and silence.

# Head-to-head with the paper's methods (written after WC was scored, before these were)

WC is not changed. Four of the seven methods in Schu et al. (Table 1) are rebuilt from the paper's
description and run on our clips, folds and test sets: SVM+openSMILE, SVM+MFCCs, SVM+sparsity, MLP+wav2vec2.
The CNN, SRL and fine-tuned wav2vec2 are not rebuilt.

- Paper's settings: 10% of training clips for validation, SVM grid C in {10, 10^4}, gamma in {10^-4, 10^-1},
  PCA to 95% variance for openSMILE, MLP 768-256-2 with AdamW, rate 3e-5, batch 128, 3 seeds for leave-one-out.
- Not stated in the paper, our choice: wav2vec2-base, last layer, 20 epochs. Speech comes from trimming, not from a speech recogniser's alignment.

**Counts as better than the paper's methods if:** WC has the highest mean AUC on new people AND the 95% interval
of its gain over the best of the four is above 0. Misleading noise is reported in the same way.

# Final model: WavLM + noise swap (written before any of these scores)

WavLM was chosen because a teammate's notebook showed it doing well on the same 15 people, so this is not
a fully independent test. It is the last model we try, and it is reported whatever it shows.

| Model | Training data | Classifier |
|---|---|---|
| paper | speech | paper's wav2vec2 + MLP (already scored: 0.832 normal, 0.576 misleading noise) |
| paper+S | speech + noise-swapped copies | same |
| WavLM | speech | logistic regression, C = 0.05, balanced classes |
| **WavLM+S** (main) | speech + noise-swapped copies | same |

WavLM: wavlm-base-plus, layers 3, 6, 9, 12, mean and SD over time. One classifier per layer, the four
probabilities are averaged. Clips as before (trimmed, not denoised, at most 20 s; the notebook used 6 s).

Claims, WavLM+S against paper. Only the ones that pass are made:

1. **Better detection:** the 95% interval of the AUC gain on new people is above 0.
2. **Harder to fool:** the interval of the gain under misleading noise is above 0, and mean AUC on normal speech is at least 0.832.
3. **More people right:** at least 12 of 15 when leaving one person out.
