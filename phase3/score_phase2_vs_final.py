"""Phase 2 against Phase 3, one step at a time, on the same clips, folds and new people.
Uses the saved predictions only, so nothing is trained here."""
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from src.data import PROJECT
from src.report import bootstrap_auc_gain

RESULTS = PROJECT / "results"
svm = pd.read_csv(RESULTS / "predictions.csv.gz").query("model == 'SVM'")
speech_model = pd.read_csv(RESULTS / "speech_model_predictions.csv.gz")
final = pd.read_csv(RESULTS / "final_model_predictions.csv.gz")

# Name shown in the table -> the predictions of that model
STEPS = {
    "Phase 2 SVM": svm[svm["variant"] == "base"],
    "Phase 2 SVM + P + S + T": svm[svm["variant"] == "PST"],
    "Phase 2 features, new classifier + S": speech_model[speech_model["variant"] == "B"],
    "wav2vec2 + clarity scores + S": speech_model[speech_model["variant"] == "WC"],
    "WavLM": final[final["variant"] == "WavLM"],
    "WavLM + S (final)": final[final["variant"] == "WavLM+S"],
}


def scores(df):
    """Score each of the 25 runs, then average them."""
    runs = [{"accuracy": accuracy_score(run["label"], run["pred"]),
             "balanced_accuracy": balanced_accuracy_score(run["label"], run["pred"]),
             "auc": roc_auc_score(run["label"], run["prob"])} for _, run in df.groupby(["seed", "fold"])]
    assert len(runs) == 25
    return pd.DataFrame(runs).mean()


steps, people = [], {}
for name, df in STEPS.items():
    df = df[df["protocol"] == "person_cv"]
    speech, swapped = df[df["test_set"] == "speech"], df[df["test_set"] == "swapped"]
    steps.append({"step": name, **scores(speech), "auc_misleading_noise": scores(swapped)["auc"]})
    people[name] = (speech["pred"] == speech["label"]).groupby([speech["person"], speech["label"]]).mean()

# What a model with no skill would get: always answer "control"
always_control = scores(STEPS["Phase 2 SVM"].query("protocol == 'person_cv' and test_set == 'speech'").assign(pred=0, prob=0.5))
steps.insert(0, {"step": "Always answer control", **always_control, "auc_misleading_noise": 0.5})

pair = pd.concat([STEPS["Phase 2 SVM"], STEPS["WavLM + S (final)"].assign(model="SVM")])   # "SVM" is the name the function expects
gains = pd.DataFrame([bootstrap_auc_gain(pair, "WavLM+S", test) for test in ["speech", "swapped"]])

steps, people = pd.DataFrame(steps).round(4), pd.DataFrame(people).round(4).reset_index()
steps.to_csv(RESULTS / "phase2_vs_final_steps.csv", index=False)
people.to_csv(RESULTS / "phase2_vs_final_people.csv", index=False)
gains.round(6).to_csv(RESULTS / "phase2_vs_final_gains.csv", index=False)
print(steps.to_string(), gains.round(3).to_string(), people.round(2).to_string(), sep="\n\n")
