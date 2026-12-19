"""Phase 3 deck: "Voice or room?" Same design as the Phase 2 deck.
Run:  python3 build_deck.py      (numbers come from ../../results, code from ../../src)"""
import csv
from statistics import median

from deck_kit import *

RES = os.path.join(PROJECT, "results")
OUT = os.path.join(os.path.dirname(HERE), "Voice or Room - Phase 3 TORGO.pptx")
load = lambda name, folder=RES: list(csv.DictReader(open(os.path.join(folder, name), encoding="utf8")))
SUMMARY, GAINS, RUNS, VOTES = load("summary.csv"), load("auc_gains.csv"), load("runs.csv"), load("leave_one_out.csv")
FINAL, FINAL_GAINS, FINAL_VOTES = load("final_model_summary.csv"), load("final_model_gains.csv"), load("final_model_leave_one_out.csv")
final = lambda v, test="speech", m="auc": next(float(r[m + "_mean"]) for r in FINAL if r["variant"] == v and r["test_set"] == test)
final_gain = lambda v, test, over="paper": next(r for r in FINAL_GAINS if (r["variant"], r["over"], r["test_set"]) == (v, over, test))
final_people = lambda v: sum(r["correct"] == "True" for r in FINAL_VOTES if r["variant"] == v and r["seed"] == "0")
BACK = {r["what"]: float(r["value"]) for r in load("background.csv")}


def score(protocol, test, variant, metric="auc_mean", model="SVM"):
    return next(float(r[metric]) for r in SUMMARY if (r["protocol"], r["test_set"], r["variant"], r["model"])
                == (protocol, test, variant, model))


def say(speaker, script, detail="", qa=()):
    words = len(script.split())
    out = f"{speaker} · SAY THIS (~{round(words / 2.3 / 5) * 5} s)\n\n{script}"
    if detail or qa:
        out += "\n\n----------\nFOR THE Q&A (do not read out)\n" + (f"\n{detail}\n" if detail else "")
        out += "".join(f"\nQ: {q}\nA: {a}\n" for q, a in qa)
    return out


S1, S2, S3 = "SPEAKER 1 (Amgad)", "SPEAKER 2 (Eyad)", "SPEAKER 3 (Ahmad)"
base, full = score("person_cv", "speech", "base"), score("person_cv", "speech", "PST")

# ===================================================================== 1 TITLE
s = new_slide(None, say(S1,
    "Good morning. We are Amgad, Eyad and Ahmad. In Phase 2 we built a model that detects dysarthria, a speech disorder, "
    "from one short recording. In Phase 3 we asked a harder question: is it hearing the voice, or the room?"))
text(s, 0.7, 0.75, 11, 0.3, R("MACHINE LEARNING PROJECT · PHASE 3 · TEAM 6", 14, TEAL, MONO, bold=True), name="!!kicker")
text(s, 0.7, 1.25, 11, 1.2, R("Voice or room?", 54, TEXT, DISPLAY), name="!!title")
A(s, text(s, 0.7, 2.5, 9, 0.9, R("Improving our dysarthria detector on TORGO, and testing it on people it has never heard", 22, MUTED), spacing=1.1))
place_bars(s, hero(0.7, 12.63, 4.95, 2.3))
A(s, text(s, 0.7, 6.5, 8, 0.35, R("Amgad Mohamed · Eyad Adel · Ahmad Reda", 18, TEXT, bold=True)))

# ===================================================================== 2 WEAK POINT
old = score("phase2_split", "speech", "base")
s = new_slide(None, say(S1,
    "Our Phase 2 baseline uses 137 sound features and an SVM, and it scored an AUC of 0.85. But we found a weak point. "
    "We split the data by recording session, not by person. So five of our six test sessions came from people the model had already heard in training. "
    "One small function fixes it: F03S02 and F03S03 are both person F03. With truly new people, the same baseline drops to 0.69.",
    "AUC: take one dysarthric and one control clip. How often does the model score the dysarthric one higher? 0.5 is a coin flip.\n"
    "0.851 is our rebuilt Phase 2 baseline (the notebook said 0.849). 0.689 is the mean of 25 runs: 5 folds of people x 5 seeds.",
    [("Is the new split your improvement?", "No. It is a fairer test, and we apply it to both models."),
     ("Why did Phase 2 report zero overlap?", "The check compared session IDs, and F03S02 is not equal to F03S03.")]))
header(s, "THE WEAK POINT", "Most of our test voices were not new")
A(s, text(s, 0.7, 2.02, 6.4, 0.3, R("The 6 test sessions in Phase 2", 18, TEXT, bold=True)))
for i, sid in enumerate(["FC03S02", "FC03S03", "M01S02", "M05S01", "MC03S02", "F01"]):
    new = sid == "F01"
    x, y = 0.7 + (i % 3) * 2.15, 2.5 + (i // 3) * 1.12
    A(s, rect(s, x, y, 2.0, 0.97, TEAL if new else AMBER, 14, radius=0.04))
    A(s, text(s, x, y + 0.13, 2.0, 0.75, [R(sid, 18, TEXT, MONO, bold=True),
                                         R("new person" if new else "also in training", 14, TEAL if new else AMBER, bold=True)], align="c"))
B, H = 4.55, 2.2
A(s, text(s, 7.9, 2.02, 4.7, 0.3, R("Baseline SVM, ROC-AUC", 18, TEXT, bold=True)))
place_bars(s, with_ribbon([(8.35, B - old * H, 1.5, old * H, SLATE, 45), (10.65, B - base * H, 1.5, base * H, SLATE, 100)]))
for x, v, lab in ((8.35, old, "Phase 2 split"), (10.65, base, "new people")):
    A(s, text(s, x, B - v * H + 0.1, 1.5, 0.45, R(f"{v:.2f}", 24, "FFFFFF" if v == base else TEXT, DISPLAY), align="c"))
    A(s, text(s, x - 0.4, B + 0.07, 2.3, 0.3, R(lab, 15, MUTED), align="c"))
code_panel(s, 0.7, 5.15, 11.93, "src/data.py", "def get_person", "return re.match", 15, mark=["return re.match"], tag="THE FIX")
footer(s)

# ===================================================================== 3 P
s = new_slide(None, say(S1,
    "The second problem was hidden in one argument. In Phase 2 we gave the denoiser a noise sample, but with stationary set to False the library ignores it. "
    "So our first change, P, is a real noise profile: we take the silence around the speech, use it as the noise sample, and set stationary to True. "
    "Now Eyad will show our main idea.",
    "If a clip has less than 250 ms of silence, we use its quietest 10% instead.",
    [("How do you know it is ignored?", "We read the noisereduce source code: only the stationary version receives y_noise."),
     ("What does stationary mean?", "The noise is assumed to stay the same through the clip, like a fan or a room hum."),
     ("Did P help?", "Barely: AUC 0.700 against 0.689. See the backup slide on the first three changes.")]))
header(s, "CHANGE P · REAL NOISE PROFILE", "Our denoiser never used the noise we gave it")
h = code_panel(s, 0.7, 2.05, 11.93, "src/audio.py", "noise_sample = audio", "stationary=False)", 15,
               mark=["stationary=False)"], tag="PHASE 2", color=AMBER)
A(s, text(s, 0.95, 2.05 + h + 0.12, 11.4, 0.35, R("stationary=False: the library ignores y_noise", 17, AMBER, bold=True)))
y2 = 2.05 + h + 0.8
h2 = code_panel(s, 0.7, y2, 11.93, "src/audio.py", "if len(silence) < MIN_SILENCE", "stationary=True)", 15,
                mark=["stationary=True)", "y_noise=silence"], tag="PHASE 3")
A(s, text(s, 0.95, y2 + h2 + 0.12, 11.4, 0.35, R("The noise now comes from the clip's own silence", 17, TEAL, bold=True)))
place_bars(s, ribbon())
footer(s)

# ===================================================================== 4 S
s = new_slide(None, say(S2,
    "Our main idea is S, the noise swap. The 2023 paper we follow warns that TORGO's background noise gives away the label. "
    "So we break that link. For every training clip we make one extra copy, and add background noise from a person in the opposite class. "
    "A control clip gets dysarthric-side noise, but it is still labelled control. The same noise now appears with both labels, so it should stop being a clue.",
    "SNR is random between 5 and 20 dB. Test clips are never changed for the main result.",
    [("What does the gain line do?", "It scales the donor noise so that the speech is louder than the noise by snr_db decibels."),
     ("Can the donor leak test data?", "No. We drop a copy if its speaker or its noise donor is in the test fold."),
     ("Is this normal noise augmentation?", "The difference is the donor: always the opposite class, always from the same dataset.")]))
header(s, "CHANGE S · NOISE SWAP", "Put the same noise behind both labels")
env = [0.5, 0.8, 0.65, 0.95, 0.7, 0.55, 0.85, 1.0, 0.7, 0.5]
noise = [0.16, 0.24, 0.14, 0.22, 0.18, 0.25, 0.15, 0.2]
def strip(x0, vals, color, top=1.35, pitch=0.3, w=0.16):
    return [(x0 + i * pitch, 2.95 - v * top / 2, w, v * top, color, 100) for i, v in enumerate(vals)]
mixed = [min(1, v * 0.8 + 0.2) for v in env]
place_bars(s, strip(0.95, env, SLATE) + strip(5.2, noise, AMBER) + strip(9.2, mixed, SLATE))
for i in range(10):   # amber core = the added noise inside the mixed clip
    A(s, rect(s, 9.2 + i * 0.3, 2.95 - 0.13, 0.16, 0.26, AMBER, 100, rounded=False))
for x, sign in ((4.2, "+"), (8.05, "=")):
    A(s, text(s, x, 2.6, 0.7, 0.7, R(sign, 34, TEXT, DISPLAY), align="c", anchor="m"))
for x, w, a_, b_, c in ((0.7, 3.4, "control speech", "label 0", SLATE), (4.75, 3.2, "background of a dysarthric clip", "", AMBER),
                        (8.95, 3.4, "extra training clip", "still label 0", SLATE)):
    A(s, text(s, x, 3.78, w, 0.65, [R(a_, 16, c, bold=True)] + ([R(b_, 15, MUTED, MONO)] if b_ else []), align="c"))
code_panel(s, 0.7, 4.6, 11.93, "src/audio.py", "speech_level =", "noisy_speech = speech", 15, mark=["noisy_speech = speech"], tag="swap_noise()")
footer(s)

# ===================================================================== 5 FINAL MODEL
s = new_slide(None, say(S2,
    "On our Phase 2 model, these changes did not raise the score. So for the final model we kept the noise swap and replaced our hand-made features. "
    "We use WavLM, a model already trained on a huge amount of speech. We take four of its layers, train one simple classifier on each, and average the four answers. "
    "That way we never pick the layer that happens to score best.",
    "Layers 3, 6, 9 and 12, mean and SD over time, logistic regression. WavLM itself is not trained further.\n"
    "We chose WavLM because it had already done well on these 15 people in a separate notebook, so this needs checking on new speakers.",
    [("Is this just hyperparameter tuning?", "No. The features are different and the training data are different. The settings were fixed before we scored it."),
     ("Why not only layer 12?", "It scored best in the notebook on the head mic, but choosing it after seeing the scores would be unfair."),
     ("What happened to the timing features?", "They were the third change, T. They made almost no difference. See the backup slides.")]))
header(s, "FINAL MODEL · WAVLM + NOISE SWAP", "A pretrained speech model, plus our noise swap")
place_bars(s, hero(0.7, 3.5, 3.1, 1.3))
A(s, text(s, 0.5, 3.95, 3.3, 0.3, R("clip, plus noise-swapped copy", 14, MUTED), align="c"))
A(s, rect(s, 4.1, 2.2, 1.9, 1.75, TEAL, 14, radius=0.05))
A(s, text(s, 4.1, 2.2, 1.9, 1.75, [R("WavLM", 22, TEAL, bold=True), R("not retrained", 14, MUTED)], align="c", anchor="m"))
for i, layer in enumerate((3, 6, 9, 12)):
    y = 2.05 + i * 0.52
    A(s, rect(s, 6.6, y, 3.5, 0.44, SURF, 100, radius=0.05))
    A(s, text(s, 6.6, y, 3.5, 0.44, R(f"layer {layer}: one classifier", 15, TEXT), align="c", anchor="m"))
A(s, text(s, 10.5, 2.35, 2.13, 1.4, [R("average", 22, TEXT, DISPLAY), R("of the 4 answers", 15, MUTED)], align="c", anchor="m"))
code_panel(s, 0.7, 4.55, 11.93, "run_final_model.py", "models = [make_pipeline", "return prob, (prob > 0.5)", 11.5, mark=["np.mean"], tag="fit_wavlm()")
footer(s)

# ===================================================================== 6 RESULTS
sw, sp_ = final_gain("WavLM+S", "swapped"), final_gain("WavLM+S", "speech")
g = lambda v: f"{float(v):+.2f}".replace("-", "−")
s = new_slide(None, say(S2,
    "To compare fairly with the paper, we rebuilt four of its methods and ran them on our clips. This is the strongest one, against our final model, always on new people. "
    "When the background noise is misleading, the paper's method drops to 0.58. Ours stays at 0.82. That gain is statistically clear. "
    "On normal speech our average is higher too, but with 15 people we cannot be sure. And both get 11 of 15 people right. "
    "Ahmad will show which part did the work.",
    "We wrote three claims before scoring. Only 'harder to mislead' passed. 'Better detection' and 'at least 12 of 15 people' did not.\n"
    "Interval: we redraw the 15 people 2,000 times and recompute the gain each time.",
    [("So did you beat the paper?", "In one way: our model is harder to mislead with background noise. We do not claim better detection on normal speech."),
     ("Which methods did you rebuild?", "SVM with openSMILE, with MFCCs and with sparsity features, and frozen wav2vec2 with a small network. Not the three heavier networks."),
     ("The paper reports 55.6% for wav2vec2. Why is yours better?", "Probably because we use many more clips per person. We also had to choose the layer and the number of epochs, which the paper does not state."),
     ("Is it better than Phase 2?", "Yes. On normal speech the AUC gain over Phase 2 is +0.167, interval +0.050 to +0.292. Accuracy goes from 63.8% to 75.6%. We calculated this interval after the main results."),
     ("What is misleading noise?", "Test clips with background noise from the opposite class added.")]))
header(s, "RESULTS", "Much harder to mislead than the paper's method")
cx = [0.7, 6.3, 9.75]
A(s, rect(s, 9.5, 1.95, 3.13, 3.95, TEAL, 8, radius=0.03))
for x, t_, c in ((cx[1], "Paper's wav2vec2, rebuilt", SLATE), (cx[2], "Our final model", TEAL)):
    A(s, text(s, x, 2.03, 3.1, 0.3, R(t_, 16, c, bold=True)))
rows = [(lab, f"{final('paper', t, m):.2f}", f"{final('WavLM+S', t, m):.2f}") for lab, t, m in
        (("ROC-AUC, misleading noise", "swapped", "auc"), ("ROC-AUC, normal speech", "speech", "auc"), ("Recall", "speech", "recall"),
         ("Precision", "speech", "precision"), ("Accuracy", "speech", "accuracy"))]
rows.append(("People classified correctly", f"{final_people('paper')} of 15", f"{final_people('WavLM+S')} of 15"))
for i, row in enumerate(rows):
    y = 2.45 + i * 0.56
    ln = dashed(s, 0.7, y, 12.63, y, LINE, 1); ln.line.dash_style = None; A(s, ln)
    for k, cell in enumerate(row):
        A(s, text(s, cx[k], y, 5.4 if k == 0 else 2.8, 0.56, R(cell, 22 if i == 0 and k else 18, TEXT, bold=i == 0), anchor="m"))
A(s, rect(s, 0.7, 6.02, 11.93, 0.68, SURF, 100, radius=0.04))
A(s, text(s, 0.95, 6.02, 11.5, 0.68, [[R(f"Misleading noise {g(sw['auc_gain'])}", 17, TEAL, bold=True), R(f"  ({g(sw['ci_low'])} to {g(sw['ci_high'])}): clear.    ", 17, TEXT),
          R(f"Normal speech {g(sp_['auc_gain'])}", 17, TEXT, bold=True), R(f"  ({g(sp_['ci_low'])} to {g(sp_['ci_high'])}): not certain.", 17, MUTED)]], anchor="m"))
place_bars(s, ribbon())
footer(s)

# ===================================================================== 7 ABLATION
ws = final_gain("WavLM+S", "swapped", "WavLM")
s = new_slide(None, say(S3,
    "We tested each part separately. Blue bars are normal speech, orange bars have misleading noise. "
    "On normal speech, the noise swap changes almost nothing. On misleading noise, WavLM alone already beats the paper's method, and the noise swap lifts it again, from 0.72 to 0.82. "
    "Added to the paper's own method, the swap helps less, and that gain is not certain. So the two parts work best together.",
    f"Noise swap added to WavLM, misleading noise: {g(ws['auc_gain'])}, 95% interval {g(ws['ci_low'])} to {g(ws['ci_high'])}.\n"
    "Gains are computed after averaging each clip over the seeds, so they can differ a little from the difference between the bars.",
    [("You train and test on the same kind of mixing. Is that fair?", "It favours us to some degree, though the people are always different. But WavLM without the swap also beats the paper's method here."),
     ("Did the swap solve the problem?", "No. On silence alone the final model still scores 0.63, and 0.5 is ideal. The paper's wav2vec2 gets 0.50 there, so it is better on that test.")]))
header(s, "WHICH PART MATTERED", "WavLM and the noise swap both help")
X1, X2, B, H = 0.7, 12.63, 5.85, 3.55
for shp in gridlines(s, X1, X2, B, H, levels=(0.25, 0.5, 0.75)): A(s, shp)
A(s, text(s, 0.7, 1.95, 11, 0.3, [[R("■ ", 14, SLATE), R("normal speech    ", 15, TEXT), R("■ ", 14, AMBER), R("speech with misleading noise", 15, TEXT), R("    ROC-AUC, new people, 25 runs", 15, MUTED)]]))
used = []
for i, (v, lab) in enumerate((("paper", "paper's wav2vec2"), ("paper+S", "paper's + noise swap"), ("WavLM", "WavLM"), ("WavLM+S", "WavLM + noise swap"))):
    x = X1 + i * 2.98 + 0.55
    for k, (test, c) in enumerate((("speech", SLATE), ("swapped", AMBER))):
        val = final(v, test)
        used.append((x + k * 0.95, B - val * H, 0.88, val * H, c, 100))
        A(s, text(s, x + k * 0.95 - .1, B - val * H - 0.37, 1.08, 0.35, R(f"{val:.2f}", 18, TEXT, bold=True), align="c"))
    A(s, text(s, x - .5, B + 0.08, 2.83, 0.32, R(lab, 17, TEXT, bold=v == "WavLM+S"), align="c"))
A(s, dashed(s, X1, B - .5 * H, X2, B - .5 * H, TEXT))
A(s, text(s, 0.7, 6.35, 8, 0.3, R("dashed line = coin flip (0.5)", 14, MUTED)))
place_bars(s, with_ribbon(used))
footer(s)

# ===================================================================== 8 WHY
level = {}
for r in load("background.csv", os.path.join(PROJECT, "features")):
    if r["background_db"]: level.setdefault(r["person"], []).append(float(r["background_db"]))
alone = BACK["AUC of background level alone, per clip"]
s = new_slide(None, say(S3,
    "Why does noise matter so much? Each dot is one person, scored by our Phase 2 model. To the left, cleaner recordings. Higher up, the model calls more of their clips dysarthric. "
    "Look at MC04: a healthy speaker with a clean recording, called dysarthric almost every time. "
    "So we measured just one number, how quiet the background is. With no machine learning, it scores 0.81, better than our SVM's 0.69. "
    "Part of the Phase 2 score came from the recording, not from the voice.",
    "Spearman correlation between background level and the baseline's answer: -0.74 over 15 people.\n"
    "Caution: slow speech with long pauses also makes the quietest part quieter, so some of the 0.81 may come from the voice.\n"
    "We did this analysis after seeing the results, to explain them.",
    [("The paper says dysarthric recordings are noisier. You say cleaner?", "Yes, in our head-mic clips. They used other clips and another noise measure. The warning is the same: recordings differ between the groups."),
     ("Then why did your Phase 2 silence test pass?", "It had very little control silence: only 7% of control clips had enough, mostly from one person.")]))
header(s, "WHY NOISE MATTERS", "The background alone predicts the label")
px0, px1, py0, py1 = 1.25, 7.6, 6.05, 2.45
fx = lambda db: px0 + (db + 52) / 30 * (px1 - px0)
fy = lambda v: py0 - v * (py0 - py1)
for v in (0, 1):
    ln = dashed(s, px0, fy(v), px1, fy(v), LINE, 1); ln.line.dash_style = None; A(s, ln)
A(s, dashed(s, px0, fy(.5), px1, fy(.5), "A3AEBD", 1))
A(s, text(s, 0.7, 1.95, 7, 0.3, [[R("● ", 14, SLATE), R("control    ", 15, TEXT), R("● ", 14, TEAL), R("dysarthric", 15, TEXT)]]))
for v, t_ in ((1, "100%"), (.5, "50%"), (0, "0%")):
    A(s, text(s, 0.55, fy(v) - .15, 0.6, 0.3, R(t_, 13, MUTED), align="r", anchor="m"))
OFF = {"MC01": (-.62, -.05), "MC02": (.13, -.05), "F01": (-.2, .1), "M04": (-.35, -.34), "MC03": (.1, -.3), "FC01": (-.62, -.15)}
for r in VOTES:
    if r["model"] == "SVM" and r["variant"] == "base":
        x, y = fx(median(level[r["person"]])), fy(float(r["share_of_clips_called_dysarthric"]))
        key = r["person"] == "MC04"
        if key: A(s, oval(s, x - .2, y - .2, .4, .4, AMBER, 35))
        A(s, oval(s, x - .09, y - .09, .18, .18, TEAL if r["label"] == "1" else SLATE))
        dx, dy = OFF.get(r["person"], (.13, -.15))
        A(s, text(s, x + dx + (.08 if key else 0), y + dy, 0.6, 0.25, R(r["person"], 12, AMBER if key else MUTED, MONO, bold=key)))
A(s, text(s, px0, 6.15, 3, 0.3, R("← cleaner recording", 14, MUTED)))
A(s, text(s, px1 - 3, 6.15, 3, 0.3, R("noisier recording →", 14, MUTED), align="r"))
A(s, text(s, px0, 6.45, 6.3, 0.3, R("height = share of the person's clips called dysarthric", 14, MUTED)))
for x, v, t_, c in ((8.2, alone, "background level,\nno model", AMBER), (10.55, base, "our baseline SVM,\n137 features", SLATE)):
    A(s, text(s, x, 1.95, 2.2, 0.8, R(f"{v:.2f}", 46, c, DISPLAY)))
    A(s, text(s, x, 2.8, 2.3, 0.6, [R(l, 15, MUTED) for l in t_.split("\n")]))
A(s, text(s, 8.2, 3.5, 4.4, 0.3, R("ROC-AUC. Higher = separates the groups better.", 14, MUTED)))
A(s, rect(s, 8.2, 4.1, 4.43, 2.55, SURF, 100, radius=0.04))
A(s, text(s, 8.45, 4.2, 3.95, 2.35, [R("MC04", 20, AMBER, MONO, bold=True),
          R("Healthy speaker, clean recording, called dysarthric in almost every clip", 17, TEXT),
          R("Background level = the quietest 10% of a clip, compared with its loudest moment", 14, MUTED)], after=7, anchor="m", spacing=1.05))
place_bars(s, ribbon())
footer(s)

# ===================================================================== 9 TAKEAWAY
s = new_slide(None, say(S3,
    "To sum up: the paper warned that the room gives the answer away. Our model is clearly harder to mislead with background noise than the paper's method. "
    "On normal speech we are not sure it is better. We had only 15 people, and silence still gives some of the answer away. "
    "The next step is not a bigger model. It is recording both groups in the same room. Thank you. We are happy to take your questions."))
text(s, 0.7, 0.75, 9, 0.3, R("TAKEAWAY", 14, TEAL, MONO, bold=True), name="!!kicker")
text(s, 0.7, 1.2, 11.9, 1.6, [R("The paper warned about the room.", 40, TEXT, DISPLAY), R("Our model is harder to mislead.", 40, TEAL, DISPLAY)], name="!!title")
place_bars(s, hero(0.7, 12.63, 3.75, 1.4))
for i, (k, v) in enumerate([("Not proven", "Better detection on normal speech. Both get 11 of 15 people right"), ("Limits", "15 people, one dataset, and silence still gives clues"),
                            ("Next", "Record both groups in the same room, then test on a second dataset")]):
    A(s, text(s, 0.7 + i * 4.1, 4.85, 3.7, 1.3, [R(k, 20, TEXT, bold=True), R(v, 18, MUTED)], after=4, spacing=1.05))
A(s, text(s, 0.7, 6.35, 11.93, 0.45, R("Questions?", 24, TEXT, DISPLAY), align="c"))

# ===================================================================== BACKUP
def backup(title, owner, detail, qa=()):
    s = new_slide(None, f"BACKUP SLIDE, owner: {owner}. Not part of the 5 minutes. In slideshow, type {len(SLIDES) + 1} and press Enter.\n\n{detail}\n"
                  + "".join(f"\nQ: {q}\nA: {a}\n" for q, a in qa))
    header(s, "BACKUP", title)
    return s


def table(s, xs, head, rows, y0=2.05, rh=0.62, size=17):
    for x, t_ in zip(xs, head):
        A(s, text(s, x, y0, 5, 0.3, R(t_, 15, TEAL, bold=True)))
    for i, row in enumerate(rows):
        y = y0 + 0.42 + i * rh
        ln = dashed(s, 0.7, y, 12.63, y, LINE, 1); ln.line.dash_style = None; A(s, ln)
        for k, cell in enumerate(row):
            w = (xs[k + 1] if k + 1 < len(xs) else 12.63) - xs[k] - .15
            A(s, text(s, xs[k], y, w, rh, R(cell, size, TEXT if k == 0 else MUTED, bold=k == 0), anchor="m"))


s = backup("How we keep test people out of training", "Speaker 1",
           "person_folds deals the 15 people into 5 groups, so each fold tests on both classes. get_training_data removes the test people, and also every noise-swapped copy whose noise donor is a test person. The assert stops the run if anyone slips through.",
           [("Where are scaling and feature selection fitted?", "Inside each training fold only, in run_once.")])
h = code_panel(s, 0.7, 2.0, 11.93, "src/data.py", "for label in [0, 1]:", "folds[i % N_FOLDS]", 14, mark=["folds[i % N_FOLDS]"], tag="person_folds()")
code_panel(s, 0.7, 2.0 + h + .22, 11.93, "src/experiments.py", "# Neither the speaker", "assert not set(train[group])", 14, mark=["assert"], tag="get_training_data()")
place_bars(s, ribbon()); footer(s)

s = backup('Change T: eight timing and voice features', 'Speaker 2',
           'The 8 features: pause_rate, pause_length, syllable_rate, articulation_rate, hnr, cpps, loudness_modulation, pitch_variation. A pause is at least 150 ms that is 25 dB quieter than the loudest moment.', [("Why not use clip length?", "It mostly tells you which sentence was read.")])
env = [.45, .8, .55, .3, .65, .95, .5, .04, .04, .04, .04, .5, .85, .4, .7, 1, .6, .35, .04, .04, .04, .04, .04, .6, .9, .5, .75, .4]
cols = [AMBER if v < .1 else TEAL for v in env]
place_bars(s, hero(0.7, 8.1, 3.2, 1.5, colors=cols, env=env))
pw = 7.4 / 28
for i in (1, 5, 12, 15, 24, 26):
    A(s, oval(s, 0.7 + (i + .5) * pw - .065, 3.2 - env[i] * .75 - .22, .13, .13, SLATE))
for a_, b_ in ((7, 11), (18, 23)):
    A(s, text(s, 0.7 + a_ * pw - .2, 3.35, (b_ - a_) * pw + .4, 0.3, R("pause", 15, AMBER, bold=True), align="c"))
A(s, text(s, 0.7, 4.1, 7.4, 0.3, R("each dot = one loudness peak, counted as a syllable", 15, MUTED)))
A(s, text(s, 8.75, 2.02, 3.9, 0.3, R("8 new numbers per clip", 18, TEXT, bold=True)))
A(s, text(s, 8.75, 2.42, 3.9, 2.1, [R("pauses: rate, length", 16, MUTED), R("syllables: with and without pauses", 16, MUTED),
                                    R("voice clarity: HNR, CPPS", 16, MUTED), R("loudness rhythm, 2 to 8 Hz", 16, MUTED),
                                    R("pitch variation", 16, MUTED)], after=5))
code_panel(s, 0.7, 4.55, 11.93, "src/features.py", "syllables, _ = find_peaks", "len(syllables) / speaking_time", 13.5,
           mark=["find_peaks"], tag="pause_and_speed()")
footer(s)


gain = next(r for r in GAINS if r["variant"] == "PST" and r["test_set"] == "speech")
correct = {v: sum(r["correct"] == "True" for r in VOTES if r["model"] == "SVM" and r["variant"] == v) for v in ("base", "PST")}
s = backup('First attempt: P + S + T did not beat the baseline', 'Speaker 2',
           'Same SVM as Phase 2, with our three changes. The interval of the AUC change includes zero. This is why we moved to a pretrained model.', ())
cx = [0.7, 5.35, 7.65, 10.35]
A(s, rect(s, 10.1, 2.0, 2.53, 3.82, TEAL, 8, radius=0.03))
for x, t_, c in ((cx[1], "Paper", MUTED), (cx[2], "Phase 2 baseline", SLATE), (cx[3], "P + S + T", TEAL)):
    A(s, text(s, x, 2.1, 2.5, 0.3, R(t_, 16, c, bold=True)))
pm = lambda v, m: f"{score('person_cv', 'speech', v, m + '_mean'):.2f} ± {score('person_cv', 'speech', v, m + '_std'):.2f}"
rows = [(lab, "accuracy only" if m == "auc" else "", pm("base", m), pm("PST", m)) for lab, m in
        (("ROC-AUC (main measure)", "auc"), ("Recall", "recall"), ("Precision", "precision"), ("F1", "f1"), ("Accuracy", "accuracy"))]
rows.append(("People classified correctly", "53 to 73%", f"{correct['base']} of 15 ({correct['base'] / .15:.0f}%)", f"{correct['PST']} of 15 ({correct['PST'] / .15:.0f}%)"))
for i, row in enumerate(rows):
    y = 2.55 + i * 0.54
    ln = dashed(s, 0.7, y, 12.63, y, LINE, 1); ln.line.dash_style = None; A(s, ln)
    for k, cell in enumerate(row):
        if cell:
            big = i in (0, 5)
            A(s, text(s, cx[k], y, 4.5 if k == 0 else 2.25, 0.54, R(cell, 18, TEXT if k != 1 else MUTED, bold=big and cell != "accuracy only"), anchor="m"))
A(s, rect(s, 0.7, 6.0, 11.93, 0.68, SURF, 100, radius=0.04))
g = lambda v: f"{float(v):+.2f}".replace("-", "−")
A(s, text(s, 0.95, 6.0, 11.5, 0.68, [[R(f"AUC change {g(gain['auc_gain'])}", 18, TEXT, bold=True),
          R(f"   95% interval {g(gain['ci_low'])} to {g(gain['ci_high'])}: no clear gain or loss", 18, MUTED)]], anchor="m"))
place_bars(s, ribbon())
footer(s)


ORDER = ["base", "P", "T", "PT", "S", "PS", "ST", "PST"]
s = backup('First attempt: all eight combinations', 'Speaker 3',
           'P and T change almost nothing. Every version with S is better on misleading noise and worse on normal speech. That told us the noise swap was worth keeping.', ())
X1, X2, B, H = 0.7, 12.63, 5.85, 4.1
for shp in gridlines(s, X1, X2, B, H, levels=(0.25, 0.5, 0.75)): A(s, shp)
A(s, rect(s, X1 + 4 * 1.49, 2.35, 4 * 1.49, B - 2.35, AMBER, 7, rounded=False))
A(s, text(s, X1 + 4 * 1.49, 2.4, 4 * 1.49 - .15, 0.3, R("with the noise swap", 15, AMBER, bold=True), align="r"))
A(s, text(s, 0.7, 1.95, 9, 0.3, [[R("■ ", 14, SLATE), R("normal speech    ", 15, TEXT), R("■ ", 14, AMBER), R("speech with misleading noise", 15, TEXT), R("    ROC-AUC, 25 runs", 15, MUTED)]]))
used = []
for i, v in enumerate(ORDER):
    x = X1 + i * 1.49 + 0.2
    for k, (test, c) in enumerate((("speech", SLATE), ("swapped", AMBER))):
        val = score("person_cv", test, v)
        used.append((x + k * 0.56, B - val * H, 0.52, val * H, c, 100))
        A(s, text(s, x + k * 0.56 - .1, B - val * H - 0.31, 0.72, 0.3, R(f"{val:.2f}", 14, TEXT, bold=True), align="c"))
    A(s, text(s, x - .2, B + 0.08, 1.5, 0.3, R("baseline" if v == "base" else "+".join(v), 16, TEXT, bold=v in ("base", "PST")), align="c"))
ch = dashed(s, X1, B - .5 * H, X2, B - .5 * H, TEXT); A(s, ch)
A(s, text(s, 0.7, 6.35, 8, 0.3, R("dashed line = coin flip (0.5)", 14, MUTED)))
place_bars(s, with_ribbon(used))
footer(s)


s = backup("Silence still gives the label away", "Speaker 2",
           "Ideal is 0.5. The baseline scores higher on raw silence than on speech, which is the paper's warning. Denoising lowers the noise but leaves a trace that still differs between the groups.",
           [("Why is the Phase 2 silence result different?", "Phase 2 used accuracy on 232 segments, with very few control speakers. Here all 15 people are covered (5,983 clips with at least 250 ms of silence).")])
f3 = lambda *a: f"{score(*a):.2f}"
table(s, [0.7, 7.6, 10.4], ["ROC-AUC on silence (0.5 = ideal)", "Phase 2 baseline", "P + S + T"], [
    ("Trained on speech, tested on raw silence", f3("person_cv", "silence_raw", "base"), f3("person_cv", "silence_raw", "PST")),
    ("Trained on speech, tested on cleaned silence", f3("person_cv", "silence_cleaned", "base"), f3("person_cv", "silence_cleaned", "PST")),
    ("Trained and tested on cleaned silence", f3("silence_only", "silence_old", "old"), f3("silence_only", "silence_new", "new"))], rh=.75, size=19)
A(s, rect(s, 0.7, 5.1, 11.93, 1.1, SURF, 100, radius=.04))
A(s, text(s, 0.95, 5.1, 11.4, 1.1, [[R("For comparison, the baseline on speech: ", 19, TEXT), R(f"{base:.2f}", 19, TEAL, bold=True)],
                                   [R(f"Tested on raw silence: paper's wav2vec2 {final('paper', 'silence_raw'):.2f}, our final model {final('WavLM+S', 'silence_raw'):.2f}", 17, MUTED)]], anchor="m", after=3))
place_bars(s, ribbon()); footer(s)

s = backup("Why we do not claim 0.94", "Speaker 3",
           "On the original Phase 2 split the improved model reaches 0.939 against 0.851. Most people there are also in training, and on 8 other splits of the same kind the baseline is slightly better on average (0.867 against 0.845). The improved model wins 3 of 8.")
sp = {(int(r["seed"]), r["variant"]): float(r["auc"]) for r in RUNS if r["protocol"] == "other_session_splits" and r["test_set"] == "speech"}
pairs = [("Phase 2", old, score("phase2_split", "speech", "PST"))] + [(str(k + 1), sp[k, "base"], sp[k, "PST"]) for k in range(8)]
B, H = 5.75, 3.2
for shp in gridlines(s, 0.7, 12.63, B, H, levels=(.25, .5, .75, 1)): A(s, shp)
used = []
for i, (lab, b_, p_) in enumerate(pairs):
    x = 0.85 + i * 1.32 + (.1 if i else 0)
    for k, (v, c) in enumerate(((b_, SLATE), (p_, TEAL))):
        used.append((x + k * .52, B - v * H, .48, v * H, c, 100))
        A(s, text(s, x + k * .52 - .1, B - v * H - .29, .68, .28, R(f"{v:.2f}", 13, TEXT, bold=True), align="c"))
    A(s, text(s, x - .2, B + .07, 1.4, .3, R(lab, 15, AMBER if i == 0 else MUTED, bold=i == 0), align="c"))
A(s, text(s, 0.7, 1.93, 10, 0.3, [[R("■ ", 14, SLATE), R("Phase 2 baseline    ", 15, TEXT), R("■ ", 14, TEAL), R("P + S + T", 15, TEXT), R("    ROC-AUC, test people overlap with training", 15, MUTED)]]))
A(s, text(s, 0.7, 6.25, 11.9, 0.4, R("Phase 2 split: we win. 8 other splits like it: the baseline wins 5.", 18, TEXT, bold=True)))
place_bars(s, with_ribbon(used)); footer(s)

s = backup("Trade-offs and limits", "Speaker 3", "All of these are in ANALYSIS.md.")
table(s, [0.7, 4.9], ["", "What it means"], [
    ("Only 15 people", "Scores swing between folds (SD about 0.16)"),
    ("Training time", "306 s per run with the noise swap, 143 s without"),
    ("Background measure", "Long pauses also lower it, so part of the 0.81 may come from the voice"),
    ("Trimming", "Kept from Phase 2 for fairness, but it treats the two groups differently"),
    ("Added later", "Background analysis and the 8 extra splits came after the results"),
    ("Scope", "One dataset, English, head mic only")], rh=.66)
place_bars(s, ribbon()); footer(s)

s = backup("Where each part lives", "everyone",
           "python run_all.py runs the first experiments; the two run_ files below run the later ones. python run_all.py --quick is a 3-minute check on a few clips. All random choices use fixed seeds.")
table(s, [0.7, 4.6, 9.9], ["File", "What it does", "Owner"], [
    ("src/data.py", "Finds the clips, makes the splits", "Speaker 1"),
    ("src/audio.py", "Phase 2 cleaning, plus P and S", "Speakers 1 and 2"),
    ("src/features.py", "137 Phase 2 features, plus T", "Speaker 2"),
    ("src/experiments.py", "Trains the models, all 8 combinations", "Speaker 3"),
    ("src/report.py", "Tables, figures and intervals", "Speaker 3"),
    ("run_paper_methods.py", "Four of the paper's methods on our clips", "Speaker 3"),
    ("run_final_model.py", "WavLM and the noise swap, the final model", "Speaker 2")], rh=.6)
place_bars(s, ribbon()); footer(s)

assert len(SLIDES) == TOTAL
finish(OUT, "Voice or room? Phase 3, dysarthria detection on TORGO")

# ---------- full script as a text file ----------
words = 0
with open(os.path.join(os.path.dirname(HERE), "Full Script.md"), "w", encoding="utf8") as f:
    f.write("# Voice or room? Full script\n")
    for i, s in enumerate(SLIDES[:9], 1):
        note = s.notes_slide.notes_text_frame.text
        who, rest = note.split("\n\n", 1)
        spoken = rest.split("\n\n----------")[0]
        words += len(spoken.split())
        f.write(f"\n## Slide {i}\n**{who.replace(' · SAY THIS', '')}**\n\n{spoken}\n")
print("spoken words:", words, "= about", round(words / 130, 1), "min at 130 words per minute")
