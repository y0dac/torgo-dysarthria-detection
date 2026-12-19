"""
STAGE 5 - RESULTS
In : predictions.csv
Out: result tables (CSV) and figures (PNG)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.data import RANDOM_STATE

METRICS = ["accuracy", "recall", "precision", "f1", "auc"]
VARIANT_ORDER = ["base", "P", "S", "T", "PS", "PT", "ST", "PST"]
BLUE, ORANGE, GREY = "#2196F3", "#FF9800", "#9E9E9E"

# Speech-only accuracy (%) on TORGO from Schu et al. 2023, Table 4
PAPER_RESULTS = {"SVM + openSMILE": 60, "SVM + MFCCs": 60, "SVM + sparsity": 73,
                 "CNN": 53, "SRL": 71, "wav2vec2 fine-tuned": 60, "wav2vec2 frozen": 56}


# ================= Tables =================
def compute_metrics(df):
    """The same five metrics as Phase 2."""
    y, pred = df["label"], df["pred"]
    has_both_classes = y.nunique() == 2
    return pd.Series({
        "accuracy": accuracy_score(y, pred),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, df["prob"]) if has_both_classes else np.nan,
    })


def score_each_run(predictions):
    """One row of metrics per trained model (= per seed and fold)."""
    keys = ["protocol", "test_set", "model", "variant", "seed", "fold"]
    return predictions.groupby(keys).apply(compute_metrics, include_groups=False).reset_index()


def summarise(runs):
    """Mean and standard deviation over the runs."""
    keys = ["protocol", "test_set", "model", "variant"]
    table = runs.groupby(keys)[METRICS].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    return table.reset_index()


def leave_one_out_table(predictions):
    """Majority vote: a person is called dysarthric if most of their clips are."""
    df = predictions[(predictions["protocol"] == "leave_one_out")
                     & (predictions["test_set"] == "speech")]
    votes = df.groupby(["model", "variant", "person", "label"])["pred"].mean().reset_index()
    votes["correct"] = (votes["pred"] > 0.5) == (votes["label"] == 1)
    return votes.rename(columns={"pred": "share_of_clips_called_dysarthric"})


def bootstrap_auc_gain(predictions, variant, test_set="speech", n_rounds=2000, protocol="person_cv"):
    """Is the gain real, or luck in which 15 people we have?
    Redraw the people many times and recompute the gain each time."""
    df = predictions[(predictions["protocol"] == protocol) & (predictions["model"] == "SVM")
                     & (predictions["test_set"] == test_set)
                     & predictions["variant"].isin(["base", variant])]
    # Average each clip over the seeds, then put both models side by side
    wide = df.pivot_table(index=["file", "person", "label"], columns="variant",
                          values="prob", aggfunc="mean").dropna().reset_index()
    people = {label: [group for _, group in part.groupby("person")]
              for label, part in wide.groupby("label")}

    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(n_rounds):
        sample = pd.concat([people[label][i] for label in [0, 1]
                            for i in rng.integers(len(people[label]), size=len(people[label]))])
        gains.append(auc_gain(sample, variant))
    low, high = np.percentile(gains, [2.5, 97.5])
    return {"variant": variant, "test_set": test_set, "auc_gain": auc_gain(wide, variant),
            "ci_low": low, "ci_high": high}


def auc_gain(wide, variant):
    return (roc_auc_score(wide["label"], wide[variant])
            - roc_auc_score(wide["label"], wide["base"]))


# ================= Figures =================
def select(summary, protocol, test_set, model="SVM"):
    """Pick rows of the summary table, indexed by variant."""
    rows = summary[(summary["protocol"] == protocol) & (summary["test_set"] == test_set)
                   & (summary["model"] == model)]
    return rows.set_index("variant")


def finish_figure(ax, title, ylabel, path):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_main_result(summary, folder):
    """Baseline vs full model on new people, all five metrics."""
    table = select(summary, "person_cv", "speech")
    x = np.arange(len(METRICS))
    fig, ax = plt.subplots(figsize=(9, 5))
    for shift, variant, name, color in [(-0.2, "base", "Phase 2 baseline", GREY),
                                        (0.2, "PST", "Improved (P+S+T)", BLUE)]:
        means = [table.loc[variant, f"{m}_mean"] for m in METRICS]
        stds = [table.loc[variant, f"{m}_std"] for m in METRICS]
        ax.bar(x + shift, means, 0.38, yerr=stds, capsize=4, color=color, label=name)
        for xi, mean in zip(x + shift, means):
            ax.text(xi, 0.03, f"{mean:.2f}", ha="center", color="white", fontweight="bold")
    ax.set_xticks(x, ["Accuracy", "Recall", "Precision", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    finish_figure(ax, "SVM on people never heard in training (mean ± SD, 25 runs)", "Score",
                  folder / "fig1_main_result.png")


def plot_ablation(summary, folder):
    """AUC for every combination of P, S and T."""
    table = select(summary, "person_cv", "speech").loc[VARIANT_ORDER]
    labels = ["Baseline"] + ["+" + "+".join(v) for v in VARIANT_ORDER[1:]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, table["auc_mean"], yerr=table["auc_std"], capsize=4,
           color=[GREY] + [BLUE] * 7)
    for i, value in enumerate(table["auc_mean"]):
        ax.text(i, 0.42, f"{value:.3f}", ha="center", color="white", fontweight="bold")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_ylim(0.4, 1.05)
    finish_figure(ax, "Ablation: which change helps? (mean ± SD, 25 runs)", "ROC-AUC",
                  folder / "fig2_ablation.png")


def plot_noise_tests(summary, folder):
    """Left: wrong-class noise added to speech. Right: silence only."""
    tests = [("speech", "Normal speech\n(higher = better)"),
             ("swapped", "Speech + wrong-class noise\n(higher = better)"),
             ("silence_cleaned", "Silence only\n(0.5 = ideal)")]
    fig, ax = plt.subplots(figsize=(9, 5))
    for shift, variant, name, color in [(-0.2, "base", "Phase 2 baseline", GREY),
                                        (0.2, "PST", "Improved (P+S+T)", ORANGE)]:
        rows = [select(summary, "person_cv", test).loc[variant] for test, _ in tests]
        means = [row["auc_mean"] for row in rows]
        x = np.arange(len(tests)) + shift
        ax.bar(x, means, 0.38, yerr=[row["auc_std"] for row in rows], capsize=4,
               color=color, label=name)
        for xi, mean in zip(x, means):
            ax.text(xi, 0.03, f"{mean:.2f}", ha="center", color="white", fontweight="bold")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(tests)), [label for _, label in tests])
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    finish_figure(ax, "Does the model listen to the voice or to the room?", "ROC-AUC",
                  folder / "fig3_noise_tests.png")


def plot_vs_paper(votes, folder):
    """Person-level accuracy next to the paper's seven models."""
    accuracy = votes[votes["model"] == "SVM"].groupby("variant")["correct"].mean() * 100
    names = list(PAPER_RESULTS) + ["Our Phase 2 baseline", "Our improved model"]
    values = list(PAPER_RESULTS.values()) + [accuracy["base"], accuracy["PST"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, values, color=["#CFD8DC"] * 7 + [GREY, BLUE])
    for i, value in enumerate(values):
        ax.text(value + 1, i, f"{value:.0f}%", va="center")
    ax.axvline(50, color="black", linestyle="--", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("People classified correctly (%), leave one person out")
    finish_figure(ax, "Next to the paper (its clips and speakers differ from ours)", "",
                  folder / "fig4_vs_paper.png")


def plot_background(votes, background, folder):
    """Does the background of a person's recordings explain the model's answer?"""
    level = background.groupby("person")["background_db"].median()
    svm = votes[votes["model"] == "SVM"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, variant, name in zip(axes, ["base", "PST"], ["Phase 2 baseline", "Improved (P+S+T)"]):
        for label, class_name, color in [(0, "Control", BLUE), (1, "Dysarthric", "#F44336")]:
            people = svm[(svm["variant"] == variant) & (svm["label"] == label)]
            x = level[people["person"]].values
            y = people["share_of_clips_called_dysarthric"].values
            ax.scatter(x, y, color=color, s=60, label=class_name)
            for xi, yi, person in zip(x, y, people["person"]):
                ax.annotate(person, (xi, yi), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Background level (dB)   cleaner <  > noisier")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of clips called dysarthric")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("The cleaner the recording, the more often it is called dysarthric",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(folder / "fig5_background.png", dpi=160)
    plt.close()


def background_table(votes, background):
    """How well does the background level ALONE predict the label? (no model at all)"""
    background = background.dropna()
    level = background.groupby(["person", "label"])["background_db"].median().reset_index()
    rows = [("AUC of background level alone, per clip",
             roc_auc_score(background["label"], -background["background_db"])),
            ("AUC of background level alone, per person",
             roc_auc_score(level["label"], -level["background_db"]))]
    for variant in ["base", "PST"]:
        people = votes[(votes["model"] == "SVM") & (votes["variant"] == variant)].merge(level)
        rho = people["background_db"].corr(people["share_of_clips_called_dysarthric"],
                                           method="spearman")
        rows.append((f"Spearman: background vs answer of the {variant} model", rho))
    return pd.DataFrame(rows, columns=["what", "value"])


# ================= Everything =================
def make_report(predictions, background, folder):
    runs = score_each_run(predictions)
    summary = summarise(runs)
    votes = leave_one_out_table(predictions)
    gains = pd.DataFrame([bootstrap_auc_gain(predictions, v, t)
                          for t in ["speech", "swapped"] for v in VARIANT_ORDER[1:]])

    runs.round(4).to_csv(folder / "runs.csv", index=False)
    summary.round(4).to_csv(folder / "summary.csv", index=False)
    votes.round(4).to_csv(folder / "leave_one_out.csv", index=False)
    gains.round(4).to_csv(folder / "auc_gains.csv", index=False)
    background_table(votes, background).round(4).to_csv(folder / "background.csv", index=False)

    plot_main_result(summary, folder)
    plot_ablation(summary, folder)
    plot_noise_tests(summary, folder)
    plot_vs_paper(votes, folder)
    plot_background(votes, background, folder)
    return summary
