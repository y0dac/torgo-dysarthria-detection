"""Scores the pretrained-speech models against the Phase 2 baseline. Run after run_speech_model.py."""
import pandas as pd
from src.data import PROJECT
from src.report import bootstrap_auc_gain, score_each_run, summarise

RESULTS = PROJECT / "results"
new = pd.read_csv(RESULTS / "speech_model_predictions.csv.gz")
old = pd.read_csv(RESULTS / "predictions.csv.gz")
old = old[(old["model"] == "SVM") & (old["variant"] == "base")
          & old["protocol"].isin(["person_cv", "leave_one_out"])]
# bootstrap_auc_gain looks for the name "SVM"; the new models are logistic regression
both = pd.concat([old, new.assign(model="SVM")], ignore_index=True)

runs = score_each_run(both[both["protocol"] == "person_cv"])
summarise(runs).drop(columns="model").round(4).to_csv(RESULTS / "speech_model_summary.csv", index=False)
pd.DataFrame([bootstrap_auc_gain(both, variant, test) for variant in ["WC", "W", "C", "B"]
              for test in ["speech", "swapped"]]).round(4).to_csv(RESULTS / "speech_model_gains.csv", index=False)

votes = both[(both["protocol"] == "leave_one_out") & (both["test_set"] == "speech")]
votes = votes.groupby(["variant", "person", "label"])["pred"].mean().reset_index()
votes["correct"] = (votes["pred"] > 0.5) == (votes["label"] == 1)
votes.round(4).to_csv(RESULTS / "speech_model_leave_one_out.csv", index=False)
