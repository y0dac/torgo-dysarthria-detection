"""Builds the PDF report. Tables come from ../../results, code from ../../src.
Run:  python3 build_report.py"""
import csv
import html
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
OUT = HERE.parent / "Phase 3 Report - Dysarthria Detection on TORGO.pdf"
BROWSER = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"


def load(name):
    return list(csv.DictReader(open(PROJECT / "results" / name, encoding="utf8")))


SUMMARY, GAINS, RUNS, VOTES = load("summary.csv"), load("auc_gains.csv"), load("runs.csv"), load("leave_one_out.csv")


def sc(protocol, test, variant, metric="auc", stat="mean", model="SVM", d=3):
    row = next(r for r in SUMMARY if (r["protocol"], r["test_set"], r["variant"], r["model"]) == (protocol, test, variant, model))
    return f"{float(row[metric + '_' + stat]):.{d}f}"


def pm(variant, metric, model="SVM"):
    values = [float(r[metric]) for r in RUNS if (r["protocol"], r["test_set"], r["variant"], r["model"])
              == ("person_cv", "speech", variant, model)]
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def gain(variant, test):
    r = next(r for r in GAINS if r["variant"] == variant and r["test_set"] == test)
    f = lambda v: f"{float(v):+.3f}".replace("-", "−")
    return f"{f(r['auc_gain'])} [{f(r['ci_low'])}, {f(r['ci_high'])}]"


def people(variant, model="SVM"):
    n = sum(r["correct"] == "True" for r in VOTES if r["variant"] == variant and r["model"] == model)
    return f"{n} of 15 ({n / .15:.0f}%)"


NEW, NEW_GAINS, NEW_VOTES = load("speech_model_summary.csv"), load("speech_model_gains.csv"), load("speech_model_leave_one_out.csv")


def nw(variant, test="speech", metric="auc"):
    row = next(r for r in NEW if r["variant"] == variant and r["test_set"] == test)
    return f"{float(row[metric + '_mean']):.3f}"


def new_gain(variant, test):
    r = next(r for r in NEW_GAINS if r["variant"] == variant and r["test_set"] == test)
    f = lambda v: f"{float(v):+.3f}".replace("-", "−")
    return f"{f(r['auc_gain'])} [{f(r['ci_low'])}, {f(r['ci_high'])}]"


def new_people(variant):
    n = sum(r["correct"] == "True" for r in NEW_VOTES if r["variant"] == variant)
    return f"{n} of 15 ({n / .15:.0f}%)"


PAPER, PAPER_GAINS = load("paper_methods_summary.csv"), load("paper_methods_gains.csv")
FINAL, FINAL_GAINS, FINAL_VOTES = load("final_model_summary.csv"), load("final_model_gains.csv"), load("final_model_leave_one_out.csv")


def pick(rows, variant, test="speech", metric="auc"):
    row = next(r for r in rows if r["variant"] == variant and r["test_set"] == test)
    return f"{float(row[metric + '_mean']):.3f}"


def gain_over(rows, variant, over, test, part="all"):
    r = next(r for r in rows if (r["variant"], r["over"], r["test_set"]) == (variant, over, test))
    f = lambda v: f"{float(v):+.3f}".replace("-", "−")
    parts = {"gain": f(r["auc_gain"]), "low": f(r["ci_low"]), "high": f(r["ci_high"])}
    return parts[part] if part != "all" else f"{parts['gain']}<br>[{parts['low']}, {parts['high']}]"


def final_people(variant):
    return sum(r["correct"] == "True" for r in FINAL_VOTES if r["variant"] == variant and r["seed"] == "0")


POOLED = load("final_model_pooled_loo.csv")
STEPS, P2_GAINS = load("phase2_vs_final_steps.csv"), load("phase2_vs_final_gains.csv")


def p2_gain(test, key):
    return f"{float(next(r for r in P2_GAINS if r['test_set'] == test)[key]):+.3f}".replace("-", "−")


def pooled(variant):
    return next(r for r in POOLED if r["variant"] == variant)


def pooled_gain(key):
    return f"{float(pooled('WavLM+S')[key]):+.3f}".replace("-", "−")


# ---------- building blocks ----------
count = {"t": 0, "f": 0, "l": 0}


def table(caption, head, rows, cls="", left=1):
    count["t"] += 1
    th = "".join(f"<th{' class=l' if i < left else ''}>{h}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i < left else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return (f'<div class="tbl {cls}"><p class="cap"><b>Table {count["t"]}.</b> {caption}</p>'
            f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>")


def figure(caption, name, width=86):
    count["f"] += 1
    body = name if name.startswith("<svg") else f'<img src="file://{PROJECT}/results/{name}" style="width:{width}%">'
    return f'<figure>{body}<figcaption><b>Figure {count["f"]}.</b> {caption}</figcaption></figure>'


def listing(caption, file, first, last):
    count["l"] += 1
    lines = (PROJECT / file).read_text(encoding="utf8").split("\n")
    a = next(i for i, l in enumerate(lines) if first in l)
    b = next(i for i, l in enumerate(lines) if i >= a and last in l)
    code = "\n".join(f'<span class="n">{i + 1:>3}</span>  {html.escape(lines[i])}' for i in range(a, b + 1))
    code = code.replace("</span>      ", "</span>  ")      # drop the function indent
    return f'<div class="lst"><p class="cap"><b>Listing {count["l"]}.</b> {caption} (<code>{file}</code>)</p><pre>{code}</pre></div>'


def pipeline():
    """Process diagram: Phase 2 steps in grey, Phase 3 additions in blue."""
    def box(x, y, w, t, sub, new=False):
        fill, line = ("#DCE8F5", "#1F5FA8") if new else ("#F1F3F5", "#8A94A0")
        out = f'<rect x="{x}" y="{y}" width="{w}" height="54" rx="4" fill="{fill}" stroke="{line}"/>'
        out += f'<text x="{x + w / 2}" y="{y + 23}" class="b">{t}</text>'
        return out + f'<text x="{x + w / 2}" y="{y + 41}">{sub}</text>'
    def arrow(x1, y1, x2, y2):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#444" marker-end="url(#a)"/>'
    s = ('<svg viewBox="-2 12 724 170" width="100%"><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         '<path d="M0,0 L8,4 L0,8 z" fill="#444"/></marker></defs><style>text{font:11px "Times New Roman";text-anchor:middle;fill:#222}.b{font-weight:bold;font-size:13px}</style>')
    xs = [0, 148, 296, 444, 592]
    for x, (t, sub) in zip(xs, [("Trim, normalise", "silence removed"), ("Denoise", "per microphone"), ("Features", "137 per clip"),
                                ("Select features", "RFECV"), ("Classify", "SVM, Random Forest")]):
        s += box(x, 20, 128, t, sub)
    for x in xs[:-1]:
        s += arrow(x + 128, 47, x + 147, 47)
    for x, (t, sub) in zip((0, 148, 296), [("S: noise swap", "extra training clips"), ("P: real noise profile", "from own silence"), ("T: timing and voice", "8 more features")]):
        s += box(x, 120, 128, t, sub, True) + arrow(x + 64, 120, x + 64, 76)
    return s + "</svg>"


V = ["base", "P", "T", "PT", "S", "PS", "ST", "PST"]
name = lambda v: "Baseline" if v == "base" else " + ".join(v)
splits = {v: [float(r["auc"]) for r in RUNS if r["protocol"] == "other_session_splits" and r["test_set"] == "speech" and r["variant"] == v] for v in ("base", "PST")}
mean = lambda x: f"{sum(x) / len(x):.3f}"

BODY = f"""
<h1>Abstract</h1>
<p>Phase 2 of this project reproduced a classical machine learning approach to detecting dysarthria from short recordings in the TORGO database. Its best model, a support vector machine (SVM) on the head-mounted microphone, reached a ROC-AUC of about 0.85. This report presents the Phase 3 work, which set out to improve that model. A review of the baseline found that five of its six test sessions belonged to people who were also in the training data. When every test person is new, the baseline falls to {sc('person_cv','speech','base')}. Three changes were then added to reduce the influence of recording noise: a noise profile taken from each clip's own silence, training clips mixed with background noise from the opposite class, and eight timing and voice features. The combined model reached {sc('person_cv','speech','PST')}, which is not a detectable change. Further tests suggest that part of the original performance comes from the recording conditions, as Schu et al. [1] warned. Pretrained speech models were tested next, and four of the paper's own methods were rebuilt and run on the same clips and people. The final model combines WavLM features with the noise-swapped training clips. Under misleading background noise it reaches {pick(FINAL,'WavLM+S','swapped')}, against {pick(FINAL,'paper','swapped')} for the paper's strongest rebuilt method, and this gain is statistically clear. On normal speech its average is also higher ({pick(FINAL,'WavLM+S')} against {pick(FINAL,'paper')}), but that difference is not certain with 15 people.</p>

<h1>1 Introduction</h1>
<p>Dysarthria is a motor speech disorder that makes speech slow, slurred and imprecise. Diagnosis relies on listening tests by specialists, and a model that flags recordings for closer attention could support them. TORGO [2] is one of the few public databases with recordings of both dysarthric and control speakers, so it is widely used for this task.</p>
<p>Schu et al. [1] questioned that use. They trained seven published classifiers on the speech in TORGO recordings, and then again on the non-speech segments alone. Six of the seven scored higher on non-speech, and one reached 100%. A classifier that can recognise a patient from silence has learned something about the recording, not about the voice.</p>
<p>Phase 2 responded to this warning by denoising the audio and by checking the trained models on silence, where they scored close to chance. Phase 3 asks whether that conclusion holds under stricter testing, and whether the method can be changed so that it depends less on the recording conditions.</p>

<h1>2 The Phase 2 baseline and its weak points</h1>
<h2>2.1 Baseline method</h2>
<p>The baseline trims silence from each clip, normalises the volume, removes noise and describes the result with 137 acoustic features, such as Mel-frequency cepstral coefficients (MFCCs), pitch, jitter and loudness. Recursive feature elimination with cross-validation (RFECV) keeps the most useful features, and an SVM and a Random Forest are trained on them. For Phase 3 the pipeline was rebuilt from the Phase 2 notebook and checked on the original split. As Table 1 shows, the rebuilt version matches closely, so later differences can be attributed to the changes under study.</p>
{table("Phase 2 results and the rebuilt baseline on the original split (head microphone).", ["", "Phase 2 notebook", "Rebuilt baseline"], [
    ["Clips used (train / test)", "6,811 / 1,373", "6,811 / 1,373"], ["Features selected", "77", "77"],
    ["SVM ROC-AUC", "0.849", sc("phase2_split", "speech", "base")], ["SVM recall", "0.909", sc("phase2_split", "speech", "base", "recall")],
    ["SVM accuracy", "0.711", sc("phase2_split", "speech", "base", "accuracy")], ["Random Forest ROC-AUC", "0.703", sc("phase2_split", "speech", "base", model="RF")]], "keep")}
<h2>2.2 Weak points</h2>
<p>The most serious problem is in the test split. Phase 2 grouped the clips by recording session, so that no session appeared in both training and test data. Several people were recorded in more than one session, however, and sessions F03S02 and F03S03, for example, are the same person. Of the six test sessions, five belong to people who also appear in training. Only speaker F01 was new to the model.</p>
<p>The second problem is in the denoising step. The notebook passes a noise sample to the <code>noisereduce</code> library but also sets <code>stationary=False</code>. In that mode the library does not use the sample, and estimates the noise from the speech itself.</p>
<p>The third concerns the silence test. At the trimming threshold used in Phase 2, 55% of dysarthric clips contained enough silence to test, against only 7% of control clips, and most of those came from one speaker. The test therefore said little about control recordings.</p>

<h1>3 Proposed improvement</h1>
<p>The three changes share one aim: to stop recording noise from acting as a clue to the label. Figure 1 shows where each one enters the pipeline. Model settings were kept at their Phase 2 values, so none of these three changes relies on hyperparameter tuning. Sections 3.4 and 3.5 describe two later models, each designed after the earlier results were known.</p>
{figure("The Phase 2 pipeline (grey) and the three Phase 3 changes (blue).", pipeline())}
<h2>3.1 Real noise profile (P)</h2>
<p>The silence before and after the speech contains only background noise. It is now used as the noise sample, with <code>stationary=True</code> so that the library applies it (Listing 1). Clips with less than 250 ms of silence use their quietest 10% of frames instead.</p>
{listing("Denoising with the clip's own silence", "src/audio.py", "if len(silence) < MIN_SILENCE", "stationary=True)")}
<h2>3.2 Noise swap (S)</h2>
<p>This is the main contribution. Each training clip gains one extra copy, mixed with background noise from a person in the opposite class at a random signal-to-noise ratio between 5 and 20 dB (Listing 2). A control clip with noise from a dysarthric recording keeps its control label. Since the same noise now occurs with both labels, it should lose its value as a clue.</p>
{listing("Mixing in the donor noise", "src/audio.py", "speech_level =", "noisy_speech = speech")}
<p>To find the noise, a trimming threshold of 25 dB is used in place of 35 dB. This gives usable silence for 3,373 control and 2,617 dysarthric clips and covers all 15 people. The trimming of the speech itself is unchanged from Phase 2.</p>
<h2>3.3 Timing and voice features (T)</h2>
<p>Dysarthria affects the timing of speech directly, but the 137 baseline features describe it only weakly. Eight features were added: pause rate, mean pause length, syllable rate with and without pauses, harmonics-to-noise ratio, smoothed cepstral peak prominence, the share of loudness variation between 2 and 8 Hz, and pitch variation in semitones. Clip length was left out because it depends mainly on the sentence being read.</p>

<h2>3.4 Pretrained speech model (W + C)</h2>
<p>The second model replaces the 137 hand-made features with the output of wav2vec2 [3], a speech recogniser trained on a large amount of ordinary speech. The recogniser is used as it is, without further training. It supplies two kinds of information for each clip. The first (W) is one of its hidden layers, averaged over time. The second (C) is a set of five clarity scores, such as how confident the recogniser is in each letter (Listing 3). Slurred speech should make it less certain.</p>
{listing("Clarity scores from the letter probabilities", "src/speech_model.py", "probs = torch.softmax", "entropy =")}
<p>A logistic regression is trained on these features and on the noise-swapped copies from Section 3.2. Every person receives the same total weight within balanced classes, so people with many clips do not dominate. The clips are trimmed but not denoised. The hidden layer and the strength of the regularisation are chosen by cross-validation among the training people only.</p>

<h2>3.5 Final model: WavLM with noise swap</h2>
<p>The final model uses WavLM [4], a newer pretrained speech model, which had been found to work well on TORGO in a separate team notebook. Its hidden layers 3, 6, 9 and 12 are summarised by their mean and standard deviation over time. One logistic regression is trained per layer, and the four probabilities are averaged, so that no layer is picked after seeing the scores (Listing 4). The training data include the noise-swapped copies from Section 3.2. All settings were taken from the notebook and were not tuned.</p>
{listing("Averaging one classifier per layer", "run_final_model.py", "models = [make_pipeline", "return prob, (prob > 0.5)")}

<h1>4 Evaluation</h1>
<p>All experiments use the head-microphone recordings described in Table 2. The main evaluation divides the 15 people into five folds, each with both classes, and repeats this with five random seeds. This gives 25 runs in which every test person is new. Both models are trained and tested on identical folds. Grouping by person corrects the evaluation and is applied to the baseline as well, so it is not counted as part of the improvement.</p>
{table("Head-microphone recordings used in the experiments.", ["Class", "People", "Sessions", "Recordings", "Used after feature extraction"], [
    ["Control", "7", "13", "5,220", "5,220"], ["Dysarthric", "8", "13", "2,998", "2,964"], ["Total", "15", "26", "8,218", "8,184"]], "keep")}
<p>The metrics are those of Phase 2, with ROC-AUC chosen as the main one before the experiments were run. Scaling and feature selection are fitted on the training folds only. A noise-swapped copy is discarded if either its speaker or its noise donor belongs to the test fold, and test clips are never augmented for the main result. Because clips from one person are not independent, confidence intervals were obtained by resampling people 2,000 times.</p>
<p>Two further tests examine the role of the recording. In the misleading-noise test, test clips carry background noise from the opposite class. In the silence tests, the models receive only background noise, and the ideal AUC is 0.5. Finally, a leave-one-person-out evaluation with a majority vote for each person follows the protocol of Schu et al. as closely as the data allow.</p>
<p>The design of the second model and two criteria for success were written down before it was scored. The first was a confidence interval for the AUC gain on new people that lies entirely above zero. The second was at least 12 of 15 people classified correctly, which would exceed the best speech result in the paper.</p>
<p>For a direct comparison, four of the seven methods in the paper were rebuilt from its description: SVMs on openSMILE, MFCC and sparsity-based features, and a small neural network on frozen wav2vec2 features. They run on the same clips, folds and test sets as the models in this report. The paper does not state the wav2vec2 version, the layer or the number of epochs, so wav2vec2-base, its last layer and 20 epochs were used. Its three heavier neural networks were not rebuilt.</p>
<p>Three claims for the final model against the strongest rebuilt method were fixed before it was scored. <i>Better detection</i> requires a confidence interval for the AUC gain on normal speech above zero. <i>Harder to mislead</i> requires the same under misleading noise, with no loss in average AUC on normal speech. <i>More people correct</i> requires at least 12 of 15.</p>

<h1>5 Results</h1>
<h2>5.1 Comparison with the baseline and the paper</h2>
<p>Table 3 compares the baseline with the first improvement (P + S + T) on new people. The later models are reported in Sections 5.4 to 5.6. The improved SVM does not outperform the baseline. The change in AUC, computed from each clip's average score over the five seeds, is {gain('PST','speech').split(' ')[0]}, with a 95% confidence interval from −0.119 to +0.052. Recall rises slightly while precision and accuracy fall. The Random Forest does not improve either: its AUC and recall both fall slightly.</p>
{table("Results on new people (mean ± standard deviation over 25 runs).", ["Metric", "SVM baseline", "SVM improved", "RF baseline", "RF improved"],
    [[lab] + [pm(v, m, mo) for mo in ("SVM", "RF") for v in ("base", "PST")] for lab, m in (("ROC-AUC", "auc"), ("Recall", "recall"), ("Precision", "precision"), ("F1", "f1"), ("Accuracy", "accuracy"))], "keep small")}
<p>Table 4 sets the person-level accuracy beside the figures reported by Schu et al. The baseline classifies 11 of the 15 people correctly and the first improved model 9. The pretrained model also classifies 11 correctly, as does the final model. This equals the best speech result in the paper but does not exceed it. All fall within the range of the published models. The comparison is approximate, since the paper used 14 speakers with 62 matched utterances each, whereas this project uses all available head-microphone clips from 15 people.</p>
{table("Person-level accuracy on speech, leaving one person out. Published values are from Schu et al. [1], Table 4.", ["Model", "Accuracy"], [
    ["SVM + openSMILE [1]", "60.0%"], ["SVM + MFCCs [1]", "60.0%"], ["SVM + sparsity-based features [1]", "73.3%"], ["CNN + Mel spectrograms [1]", "53.3%"],
    ["SRL + Mel spectrograms [1]", "71.1%"], ["MLP + fine-tuned wav2vec2 [1]", "60.0%"], ["MLP + wav2vec2 [1]", "55.6%"],
    ["<b>Phase 2 baseline (SVM)</b>", f"<b>{people('base')}</b>"], ["<b>First improvement, P + S + T (SVM)</b>", f"<b>{people('PST')}</b>"], ["<b>Pretrained model, W + C</b>", f"<b>{new_people('WC')}</b>"], ["<b>Final model, WavLM + S</b>", f"<b>{final_people('WavLM+S')} of 15 (73%)</b>"]], "keep half small")}
<h2>5.2 Ablation study</h2>
<p>All eight combinations of the three changes were tested, as shown in Table 5 and Figure 2. The noise profile and the timing features leave the score on normal speech almost unchanged. The noise swap has a visible effect in both directions: every version that includes it scores higher on misleading noise and lower on normal speech.</p>
{table("Ablation of the three changes (SVM, new people). Brackets give 95% confidence intervals for the change in AUC against the baseline.", ["Variant", "AUC, normal speech", "Change", "AUC, misleading noise", "Change"],
    [[name(v), sc("person_cv", "speech", v), "" if v == "base" else gain(v, "speech"), sc("person_cv", "swapped", v), "" if v == "base" else gain(v, "swapped")] for v in V], "keep small")}
<p class="note">AUC values are means over the 25 runs. The changes are computed from scores averaged over the seeds, so they can differ slightly from the difference between the means.</p>
{figure("ROC-AUC on normal speech for every combination of the three changes. The dashed line marks chance.", "fig2_ablation.png", 70)}
<p>On misleading noise the baseline drops to {sc('person_cv','swapped','base')}, which is chance level, while the full model keeps {sc('person_cv','swapped','PST')}. The interval for this gain just includes zero. Among the seven variants, only S + T has an interval above zero, and with seven comparisons that result should be read with caution.</p>
<h2>5.3 Silence tests</h2>
<p>Table 6 shows that silence still reveals the label. The baseline trained on speech reaches {sc('person_cv','silence_raw','base')} on raw silence, higher than its {sc('person_cv','speech','base')} on speech. This contradicts the Phase 2 conclusion that the model listens to the speaker and not to the room. Models trained and tested on silence also score well above 0.5, whichever denoising is used.</p>
{table("ROC-AUC on silence only (SVM, new people). The ideal value is 0.5.", ["Test", "Baseline", "Improved"], [
    ["Trained on speech, tested on raw silence", sc("person_cv", "silence_raw", "base"), sc("person_cv", "silence_raw", "PST")],
    ["Trained on speech, tested on cleaned silence", sc("person_cv", "silence_cleaned", "base"), sc("person_cv", "silence_cleaned", "PST")],
    ["Trained and tested on cleaned silence", sc("silence_only", "silence_old", "old"), sc("silence_only", "silence_new", "new")],
    ["Trained and tested on raw silence (no cleaning)", {"x": sc("silence_only", "silence_raw", "raw")}["x"], "same data"]], "keep")}

<h2>5.4 Pretrained speech model</h2>
<p>Table 7 compares the second model with the baseline on the same folds. Its average is higher on all five metrics. The AUC gain on normal speech is {new_gain('WC','speech').split(' ')[0]}, but its 95% interval runs from −0.039 to +0.227 and includes zero. Neither criterion for success was therefore met. On misleading noise the gain is {new_gain('WC','swapped').split(' ')[0]}, with an interval from +0.045 to +0.343, which is clear evidence that the model is harder to mislead.</p>
{table("The pretrained model and its parts on new people (means over 25 runs). B uses the Phase 2 features with the new classifier. Brackets give 95% confidence intervals for the change in AUC against the baseline.", ["Measure", "Baseline", "W + C", "W only", "C only", "B"],
    [[lab] + [nw(v, t, m) for v in ("base", "WC", "W", "C", "B")] for lab, t, m in (("ROC-AUC", "speech", "auc"), ("Recall", "speech", "recall"), ("Precision", "speech", "precision"), ("F1", "speech", "f1"), ("Accuracy", "speech", "accuracy"), ("AUC, misleading noise", "swapped", "auc"), ("AUC, raw silence (ideal 0.5)", "silence_raw", "auc"))]
    + [["People correct (of 15)"] + [new_people(v).split(" ")[0] for v in ("base", "WC", "W", "C", "B")]]
    + [["Change, normal speech", ""] + [new_gain(v, "speech").replace(" [", "<br>[") for v in ("WC", "W", "C", "B")]]
    + [["Change, misleading noise", ""] + [new_gain(v, "swapped").replace(" [", "<br>[") for v in ("WC", "W", "C", "B")]], "keep small")}
<p>The columns on the right show where the gain comes from. The hidden layer alone performs almost as well as the full model, so the clarity scores add little to it. The Phase 2 features with the new classifier gain much less, which points to the pretrained features as the main cause. The clarity scores alone classify 12 of 15 people correctly. They were not the model chosen in advance, and a difference of one person may be chance, so this is not presented as a success.</p>

<h2>5.5 The paper's methods on the same data</h2>
<p>Table 8 places the W + C model beside the four rebuilt methods. The frozen wav2vec2 method scores highest on normal speech, above W + C, so that model does not improve on the paper. It also performs far better here than the 55.6% accuracy reported in the paper, probably because many more clips per person were available. Under misleading noise, however, its AUC falls from {pick(PAPER,'wav2vec2')} to {pick(PAPER,'wav2vec2','swapped')}.</p>
{table("Methods of Schu et al. [1], rebuilt and run on the same clips and folds as W + C (mean AUC over 25 runs).", ["Method", "Normal speech", "Misleading noise", "Raw silence (ideal 0.5)"],
    [[lab] + [pick(PAPER, v, t) for t in ("speech", "swapped", "silence_raw")] for lab, v in (("Frozen wav2vec2 + MLP [1]", "wav2vec2"), ("SVM + openSMILE [1]", "openSMILE"), ("SVM + MFCCs [1]", "MFCC"), ("SVM + sparsity-based features [1]", "sparsity"), ("W + C (Section 3.4)", "WC"))], "keep small")}
<h2>5.6 Final model</h2>
<p>Table 9 compares the final model with the paper's wav2vec2 method, and shows the effect of each part. Under misleading noise the final model gains {gain_over(FINAL_GAINS,'WavLM+S','paper','swapped','gain')} in AUC, with a 95% interval from {gain_over(FINAL_GAINS,'WavLM+S','paper','swapped','low')} to {gain_over(FINAL_GAINS,'WavLM+S','paper','swapped','high')}, and its average on normal speech is not lower. The claim that it is harder to mislead is therefore supported. The other two claims are not. The gain on normal speech is {gain_over(FINAL_GAINS,'WavLM+S','paper','speech','gain')} with an interval that includes zero, and {final_people('WavLM+S')} of 15 people are classified correctly, the same number as for the paper's method.</p>
{table("The final model, its parts and the strongest rebuilt method of the paper on new people (means over 25 runs). S marks training with noise-swapped clips. Brackets give 95% confidence intervals for the change in AUC against the paper's method.", ["Measure", "Paper's wav2vec2", "Paper's + S", "WavLM", "WavLM + S (final)"],
    [[lab] + [pick(FINAL, v, t, m) for v in ("paper", "paper+S", "WavLM", "WavLM+S")] for lab, t, m in (("ROC-AUC", "speech", "auc"), ("Recall", "speech", "recall"), ("Precision", "speech", "precision"), ("F1", "speech", "f1"), ("Accuracy", "speech", "accuracy"), ("AUC, misleading noise", "swapped", "auc"), ("AUC, raw silence (ideal 0.5)", "silence_raw", "auc"))]
    + [["People correct (of 15)"] + [str(final_people(v)) for v in ("paper", "paper+S", "WavLM", "WavLM+S")]]
    + [[lab, ""] + [gain_over(FINAL_GAINS, v, "paper", t) for v in ("paper+S", "WavLM", "WavLM+S")] for lab, t in (("Change, normal speech", "speech"), ("Change, misleading noise", "swapped"))], "keep small")}
<p>Both parts contribute to the gain. WavLM alone already resists misleading noise better than the paper's method, and the noise swap adds a further {gain_over(FINAL_GAINS,'WavLM+S','WavLM','swapped','gain')} to WavLM, with an interval from {gain_over(FINAL_GAINS,'WavLM+S','WavLM','swapped','low')} to {gain_over(FINAL_GAINS,'WavLM+S','WavLM','swapped','high')}. Added to the paper's own method, the noise swap brings a smaller gain that is not certain.</p>
<h2>5.7 From Phase 2 to the final model</h2>
<p>Table 10 puts the steps between the Phase 2 baseline and the final model side by side. On new people the baseline is only slightly more accurate than always answering "control". The final model improves on the baseline in AUC by {p2_gain('speech','auc_gain')} on normal speech, with a 95% interval from {p2_gain('speech','ci_low')} to {p2_gain('speech','ci_high')}, and by {p2_gain('swapped','auc_gain')} under misleading noise ({p2_gain('swapped','ci_low')} to {p2_gain('swapped','ci_high')}). Both gains use the average score of each clip over the five seeds, and their intervals were calculated after the main results. The intervals lie above zero, so the gain over Phase 2 is clear, although the number of people classified correctly stays at 11 of 15.</p>
{table("From the Phase 2 baseline to the final model, on new people (means over 25 runs). S marks training with noise-swapped clips.", ["Model", "Accuracy", "Balanced accuracy", "ROC-AUC", "AUC, misleading noise"],
    [[r["step"].replace("control", '"control"')] + [f"{float(r[k]):.1%}" for k in ("accuracy", "balanced_accuracy")] + [f"{float(r[k]):.3f}" for k in ("auc", "auc_misleading_noise")] for r in STEPS], "keep small")}
<p>The largest rise comes with the WavLM features. The new classifier and the noise swap together add little to the Phase 2 features, so the features matter more than the classifier. The noise swap lowers accuracy slightly, and its benefit appears under misleading noise. Cleaning and settings also differ between some steps, so the table does not give the exact share of each part.</p>
<h2>5.8 A second check with all clips pooled</h2>
<p>A separate team notebook also tested WavLM by leaving one person out at a time. It scores all left-out clips together in one AUC, whereas Section 5.6 averages the AUC of 25 runs. To allow a comparison, the saved predictions of this project were scored in the same way after the main results were known. Table 11 gives both. The two kinds of AUC should not be mixed, because pooling also requires scores to be comparable between people.</p>
{table("Leave one person out on the head microphone, with all clips pooled. The notebook uses 8,218 clips and this project 8,184.", ["Model", "Source", "ROC-AUC", "Accuracy"], [
    ["Phase 2 features (SVM)", "Notebook", "0.651", "63.2%"],
    ["WavLM, layer chosen on training people", "Notebook", "0.786", "72.0%"],
    ["WavLM, layer 12 (best of four on the test)", "Notebook", "0.832", "78.1%"]]
    + [[lab, "This project", f"{float(pooled(v)['auc']):.3f}", f"{float(pooled(v)['accuracy']):.1%}"] for lab, v in (("Paper's wav2vec2 method, rebuilt", "paper"), ("WavLM, four layers averaged", "WavLM"), ("WavLM + S (final)", "WavLM+S"))], "keep small", 2)}
<p>The final model is again ahead of the paper's method, by {pooled_gain('auc_gain')}, but the 95% interval from {pooled_gain('ci_low')} to {pooled_gain('ci_high')} includes zero. Better detection on normal speech therefore remains unproven. The notebook's fair result is the one with the layer chosen on training people, since layer 12 stands out only once the test scores are known. Averaging the four layers avoids that choice.</p>
<h2>5.9 Array microphone</h2>
<p>The same notebook covered the array microphone, which the final model was not tested on. As Table 12 shows, WavLM scores above the Phase 2 features there too, but the intervals are wide and overlap.</p>
{table("Array microphone results from the separate notebook (leave one person out, 9,415 clips pooled).", ["Model", "Accuracy", "Recall", "F1", "ROC-AUC", "95% interval of AUC"], [
    ["Phase 2 features (SVM)", "0.612", "0.582", "0.503", "0.636", "0.402 to 0.922"],
    ["WavLM, layer chosen on training people", "0.630", "0.607", "0.526", "0.684", "0.489 to 0.905"],
    ["WavLM layer 3", "0.666", "0.638", "0.563", "0.738", "0.550 to 0.931"],
    ["WavLM layer 6", "0.686", "0.616", "0.570", "0.726", "0.553 to 0.920"],
    ["WavLM layer 9", "0.696", "0.609", "0.575", "0.726", "0.552 to 0.931"],
    ["WavLM layer 12", "0.692", "0.613", "0.573", "0.730", "0.561 to 0.918"]], "keep small")}

<h1>6 Discussion</h1>
<h2>6.1 Why the first improvement did not raise the score</h2>
<p>After the main results were known, one further quantity was measured to explain them: the background level of each clip, defined as the loudness of its quietest 10% relative to its loudest moment. Used alone, with no model, this value separates the classes with an AUC of 0.81 per clip. The baseline SVM with 137 features achieves {sc('person_cv','speech','base')} on new people.</p>
<p>Figure 3 shows that the errors follow the same quantity. Speaker MC04 is a control whose recordings are cleaner than those of the other controls, and almost all of these clips are classified as dysarthric. Speaker F03 is dysarthric with the noisiest recordings in that group, and is mostly classified as control. Across the 15 people, the rank correlation between background level and the baseline's answer is −0.74.</p>
<p>The most plausible explanation is that part of the baseline's score on TORGO comes from the recording conditions. The noise swap weakens that shortcut, which would lower the score on ordinary clips and raise it on misleading ones, as observed. The experiments are consistent with this explanation but do not prove it. The better noise profile was not enough on its own, since denoising lowers the noise but leaves traces that still differ between the groups.</p>
{figure("Background level of each person's recordings and the share of their clips classified as dysarthric.", "fig5_background.png", 80)}
<p>The direction of the bias differs from the paper. Schu et al. measured lower signal-to-noise ratios for dysarthric speakers, whereas the head-microphone clips here are cleaner for that group. The two studies use different clips and different noise measures. The practical warning is the same in both cases, because the recordings of the two groups are not comparable.</p>
<p>The W + C model depends less on this shortcut, though not entirely. Its AUC on raw silence is {nw('WC','silence_raw')}, against {nw('base','silence_raw')} for the baseline, and it still classifies most clips of MC04 as dysarthric. F03, F04 and M03 are mostly classified as control.</p>
<h2>6.2 What the final model adds to the paper</h2>
<p>Schu et al. showed that recording conditions can reveal the label in TORGO, but did not propose a remedy. The noise swap is a simple one, and the misleading-noise test measures whether it works. The final model was trained on clips mixed in the same way as those in this test, although with different people, so the test favours it to some degree. WavLM without the noise swap also improves on the paper's method in this test, which suggests that the gain is not only an effect of matching training and test conditions.</p>
<p>The problem is reduced and not solved. On raw silence the final model still scores {pick(FINAL,'WavLM+S','silence_raw')}, whereas the paper's wav2vec2 method is at chance level with {pick(FINAL,'paper','silence_raw')}. The final model also makes the same four errors as that method: MC04 is classified as dysarthric, and F03, F04 and M03 as control.</p>
<h2>6.3 The risk of a single split</h2>
<p>On the original Phase 2 split the first improvement (P + S + T) reaches {sc('phase2_split','speech','PST')}, against {sc('phase2_split','speech','base')} for the baseline. This is not claimed as a gain. Most of the test people in that split are also in training. When the same kind of split was repeated with eight other seeds, the baseline was slightly better on average ({mean(splits['base'])} against {mean(splits['PST'])}) and won five of the eight.</p>
<h2>6.4 Trade-offs</h2>
<p>The noise swap almost doubles the training set. One run took 306 seconds on average with all three changes and 143 seconds for the baseline, measured with ten runs in parallel on an Apple M4. It also needs an additional feature extraction pass. The noise profile and the timing features add little cost, but they could be removed with almost no effect on the results. Each pretrained model needs a download of about 380 MB and about 11 minutes (measured for wav2vec2) to process all clips on the same computer, after which training is fast. Such features are also harder to interpret than pitch or jitter.</p>
<h2>6.5 Limitations</h2>
<p>Only 15 people are available, and the AUC of the baseline ranges from 0.41 to 0.96 between folds. The 25 runs reuse the same people and are not independent experiments. The background measure is also not a pure measure of the room, because long pauses in slow speech lower it too, so some of its predictive value may come from the voice.</p>
<p>The Phase 2 trimming was kept so that the comparison would be fair, although it treats the two classes differently. RFECV uses internal folds that are not grouped by person, as in Phase 2. The misleading-noise test was added to the plan before any results were seen, while the background analysis and the eight additional splits were added afterwards to explain them. The pretrained models were also designed after earlier results on the same 15 people, and WavLM was chosen because it had already done well on them. The final result therefore needs confirmation on new speakers. The work covers one database, in English, and the final model was tested on the head microphone only.</p>

<h1>7 Conclusion</h1>
<p>On new people the final model, WavLM with noise-swapped training clips, raises the AUC from {float(STEPS[1]['auc']):.3f} for the Phase 2 baseline to {float(STEPS[-1]['auc']):.3f}, which is a clear gain. It is also clearly harder to mislead with background noise than the strongest rebuilt method of the paper, with an AUC of {pick(FINAL,'WavLM+S','swapped')} against {pick(FINAL,'paper','swapped')}. Its average AUC on normal speech is also higher, but this is not certain with 15 people, and it classifies the same number of people correctly. The first three changes alone did not improve detection. The stricter evaluation also showed that the Phase 2 score was inflated by speakers shared between training and test data, and that recording conditions in TORGO carry much of the information about the label.</p>
<p>Further progress is likely to depend on more speakers and better matched recordings. Future work should record both groups in the same room with the same equipment, test on a second database, and report silence and misleading-noise results next to accuracy.</p>

<h1>Reproducibility</h1>
<p>The first set of experiments runs with <code>python run_all.py</code>, which downloads the data, extracts the features and produces the tables and figures. The W + C model then runs with <code>run_speech_features.py</code> and <code>run_speech_model.py</code>, the paper's methods with <code>run_paper_methods.py</code>, and the final model with <code>run_final_model.py</code>. Each has a matching scoring script. These steps need the packages in <code>requirements_speech_model.txt</code>. Random seeds are fixed and library versions are pinned. The README describes each file, and a shorter test run is available with the <code>--quick</code> option.</p>

<h1>References</h1>
<p class="ref">[1] G. Schu, P. Janbakhshi, and I. Kodrasi, “On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches,” in <i>Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP)</i>, 2023, arXiv:2211.08833.</p>
<p class="ref">[2] F. Rudzicz, A. K. Namasivayam, and T. Wolff, “The TORGO database of acoustic and articulatory speech from speakers with dysarthria,” <i>Language Resources and Evaluation</i>, vol. 46, no. 4, 2012.</p>
<p class="ref">[3] A. Baevski, H. Zhou, A. Mohamed, and M. Auli, “wav2vec 2.0: A framework for self-supervised learning of speech representations,” in <i>Advances in Neural Information Processing Systems</i>, vol. 33, 2020.</p>
<p class="ref">[4] S. Chen et al., “WavLM: Large-scale self-supervised pre-training for full stack speech processing,” <i>IEEE Journal of Selected Topics in Signal Processing</i>, vol. 16, no. 6, 2022.</p>
"""

CSS = """
@page { size: A4; margin: 23mm 25mm 20mm;
  @top-right { content: "Dysarthria detection on TORGO: Phase 3 report"; font: italic 9pt "Times New Roman"; color: #777; }
  @bottom-center { content: counter(page); font: 10pt "Times New Roman"; color: #444; } }
@page :first { @top-right { content: none } @bottom-center { content: none } }
body { font: 12pt/1.28 "Times New Roman", serif; color: #111; text-align: justify; margin: 0; }
h1 { font-size: 15pt; color: #1F3A5F; margin: 18pt 0 6pt; break-after: avoid; text-align: left; }
h2 { font-size: 13pt; color: #1F3A5F; margin: 13pt 0 4pt; break-after: avoid; text-align: left; }
p { margin: 0 0 8pt; orphans: 3; widows: 3; }
code { font: 10pt Menlo, monospace; }
table { border-collapse: collapse; width: 100%; font-size: 10.5pt; line-height: 1.2; }
th { text-align: center; background: #1F3A5F; color: #fff; padding: 4pt 6pt; -webkit-print-color-adjust: exact; }
td { border: .6pt solid #BFC5CC; padding: 3.5pt 6pt; text-align: center; } .l { text-align: left; }
.small table { font-size: 9.5pt; } .small td, .small th { padding: 2.6pt 5pt; } .half table { width: 70%; margin: 0 auto; } .half td, .half th { padding: 2pt 5pt; }
.tbl { margin: 10pt auto 13pt; } .keep, .lst, figure { break-inside: avoid; }
.cap, figcaption { font-size: 10pt; text-align: center; margin: 0 0 4pt; break-after: avoid; }
figure { margin: 10pt 0 13pt; text-align: center; } figcaption { margin-top: 5pt; }
.note { font-size: 10pt; margin-top: -8pt; }
.lst { margin: 8pt 0 12pt; } .lst .cap { text-align: left; }
pre { font: 8pt/1.45 Menlo, monospace; text-align: left; margin: 0; padding: 7pt 8pt; background: #F4F6F8; border: .6pt solid #D5DAE0; -webkit-print-color-adjust: exact; } .n { color: #98A1AC; }
.ref { padding-left: 22pt; text-indent: -22pt; text-align: left; }
.cover { height: 245mm; text-align: center; break-after: page; box-sizing: border-box; padding-top: 14mm; }
.cover .u { font-size: 17pt; font-weight: bold; color: #1F3A5F; margin: 0; } .cover .f { font-size: 14pt; margin: 3pt 0 34mm; }
.cover .k { font-size: 14pt; margin: 0 0 9mm; } .cover .t { border-top: 1.5pt solid #1F3A5F; border-bottom: 1.5pt solid #1F3A5F; padding: 8mm 4mm; font-size: 22pt; line-height: 1.25; font-weight: bold; color: #1F3A5F; margin: 0 0 24mm; }
.cover table { width: 74%; margin: 0 auto; font-size: 12pt; } .cover td { text-align: left; padding: 6pt 9pt; }
.toc { break-after: page; } .toc div { display: flex; text-align: left; margin: 4.5pt 0; } .toc .s { padding-left: 16pt; }
.toc i { flex: 1; border-bottom: 1pt dotted #999; margin: 0 5pt 4pt; } .toc .h { font-size: 15pt; font-weight: bold; color: #1F3A5F; margin-bottom: 10pt; }
"""
COVER = """<div class="cover"><p class="u">Cairo University</p><p class="f">Faculty of Engineering</p>
<p class="k">Machine Learning Project, Phase 3</p>
<p class="t">Voice or Room? Improving and Re-evaluating Dysarthria Detection on the TORGO Database</p>
<table><tr><td><b>Team</b></td><td>Team 6</td></tr><tr><td><b>Submitted by</b></td><td>Amgad Mohamed<br>Eyad Adel<br>Ahmad Reda</td></tr>
<tr><td><b>Date</b></td><td>December 2026</td></tr></table></div>"""
HEADS = re.findall(r"<h([12])>(.*?)</h\1>", BODY)


def render(pages):
    toc = "".join(f'<div class="{"s" if l == "2" else ""}"><span>{t}</span><i></i><span>{p}</span></div>' for (l, t), p in zip(HEADS, pages))
    src = HERE / "report.html"
    src.write_text(f'<!DOCTYPE html><html lang="en-GB"><meta charset="utf-8"><title>Phase 3 Report</title><style>{CSS}</style>'
                   f'<body>{COVER}<div class="toc"><p class="h">Contents</p>{toc}</div>{BODY}</body></html>', encoding="utf8")
    subprocess.run([BROWSER, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={OUT}", src.as_uri()], check=True, capture_output=True, timeout=120)
    src.unlink()
    text = subprocess.run(["pdftotext", "-layout", str(OUT), "-"], capture_output=True, text=True).stdout.split("\f")
    found, start = [], 2            # page 1 = cover, page 2 = contents
    for _, t in HEADS:
        start = next(i for i in range(start, len(text)) if re.search(rf"^\s*{re.escape(t)}\s*$", text[i], re.M))
        found.append(start + 1)
    return found


pages = render([0] * len(HEADS))
assert render(pages) == pages       # second pass: contents now has the right page numbers
print("saved", OUT, "| pages", pages)
