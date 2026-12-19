"""Scores our pretrained model (WC) against the paper's methods. Run after run_paper_methods.py."""
import pandas as pd
from src.data import PROJECT
from src.report import bootstrap_auc_gain, score_each_run, summarise

RESULTS = PROJECT / "results"
METHODS = ["openSMILE", "MFCC", "sparsity", "wav2vec2"]
ours = pd.read_csv(RESULTS / "speech_model_predictions.csv.gz")
ours = ours[ours["variant"] == "WC"]
paper = pd.read_csv(RESULTS / "paper_methods_predictions.csv.gz")
both = pd.concat([ours, paper], ignore_index=True).assign(model="SVM")   # name expected by bootstrap_auc_gain

runs = score_each_run(both[both["protocol"] == "person_cv"])
summary = summarise(runs).drop(columns="model").round(4)
summary.to_csv(RESULTS / "paper_methods_summary.csv", index=False)

# Gain of WC over each method: that method takes the place of "base"
gains = []
for method in METHODS:
    pair = both[both["variant"].isin(["WC", method])].replace({"variant": {method: "base"}})
    gains += [{"over": method, **bootstrap_auc_gain(pair, "WC", test)} for test in ["speech", "swapped"]]
gains = pd.DataFrame(gains).round(4)
gains.to_csv(RESULTS / "paper_methods_gains.csv", index=False)

votes = both[(both["protocol"] == "leave_one_out") & (both["test_set"] == "speech")]
votes = votes.groupby(["variant", "seed", "person", "label"])["pred"].mean().reset_index()
votes["correct"] = (votes["pred"] > 0.5) == (votes["label"] == 1)
votes.round(4).to_csv(RESULTS / "paper_methods_leave_one_out.csv", index=False)

if __name__ == "__main__":
    print(summary[["test_set", "variant", "accuracy_mean", "recall_mean", "precision_mean", "f1_mean", "auc_mean", "auc_std"]].round(3).to_string())
    print(gains.to_string())
    print(votes.groupby(["variant", "seed"])["correct"].sum().unstack())
