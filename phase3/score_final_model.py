"""Scores the final model against the paper's method. Run after run_final_model.py."""
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from src.data import PROJECT
from src.report import bootstrap_auc_gain, score_each_run, summarise

RESULTS = PROJECT / "results"
df = pd.read_csv(RESULTS / "final_model_predictions.csv.gz").assign(model="SVM")   # name expected by bootstrap_auc_gain

summary = summarise(score_each_run(df[df["protocol"] == "person_cv"])).drop(columns="model").round(4)
summary.to_csv(RESULTS / "final_model_summary.csv", index=False)

# Gain of each model over another one, which takes the place of "base"
gains = []
for new, old in [("WavLM+S", "paper"), ("paper+S", "paper"), ("WavLM", "paper"), ("WavLM+S", "WavLM")]:
    pair = df[df["variant"].isin([new, old])].replace({"variant": {old: "base"}})
    gains += [{"over": old, **bootstrap_auc_gain(pair, new, test)} for test in ["speech", "swapped"]]
gains = pd.DataFrame(gains).round(4)
gains.to_csv(RESULTS / "final_model_gains.csv", index=False)

votes = df[(df["protocol"] == "leave_one_out") & (df["test_set"] == "speech")]
votes = votes.groupby(["variant", "seed", "person", "label"])["pred"].mean().reset_index()
votes["correct"] = (votes["pred"] > 0.5) == (votes["label"] == 1)
votes.round(4).to_csv(RESULTS / "final_model_leave_one_out.csv", index=False)

# Extra check, added after the main results: leave one person out, all clips pooled into one AUC
left_out = df[(df["protocol"] == "leave_one_out") & (df["test_set"] == "speech")]
clips = left_out.groupby(["variant", "file", "label"])["prob"].mean().reset_index()   # average over the seeds
pooled = []
for variant, part in clips.groupby("variant"):
    row = {"variant": variant, "auc": roc_auc_score(part["label"], part["prob"]),
           "accuracy": accuracy_score(part["label"], part["prob"] > 0.5)}
    if variant != "paper":
        pair = left_out[left_out["variant"].isin([variant, "paper"])].replace({"variant": {"paper": "base"}})
        gain = bootstrap_auc_gain(pair, variant, protocol="leave_one_out")
        row.update({key: gain[key] for key in ["auc_gain", "ci_low", "ci_high"]})
    pooled.append(row)
pooled = pd.DataFrame(pooled).round(4)
pooled.to_csv(RESULTS / "final_model_pooled_loo.csv", index=False)

print(summary[["test_set", "variant", "accuracy_mean", "recall_mean", "precision_mean", "f1_mean", "auc_mean", "auc_std"]].round(3).to_string())
print(gains.to_string())
print(pooled.to_string())
print(votes.groupby(["variant", "seed"])["correct"].sum().unstack())
