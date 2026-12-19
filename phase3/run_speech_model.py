"""Second improvement: trains and tests the pretrained-speech models.
Design and pass mark: SPEECH_MODEL_DESIGN.md. Run run_speech_features.py first."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT, SEEDS, person_folds
from src.features import PHASE2_FEATURES
from src.speech_model import LAYERS

STRENGTHS = [0.0001, 0.001, 0.01]
FEATURES = PROJECT / "features"
TEST_SETS = ["speech", "swapped", "silence"]


def load(kind):
    info = pd.read_csv(FEATURES / f"w2v_{kind}.csv")
    saved = np.load(FEATURES / f"w2v_{kind}.npz")
    source = {"speech": "speech_old", "swapped": "swapped_old", "silence": "silence_raw"}[kind]
    phase2 = pd.read_csv(FEATURES / f"{source}.csv").set_index("file").loc[info["file"], PHASE2_FEATURES]
    return info, saved["W"], saved["C"], phase2.to_numpy()


DATA = {kind: load(kind) for kind in TEST_SETS}


def columns(kind, variant, layer):
    """WC = main model, W / C = its two parts, B = Phase 2 features."""
    _, W, C, phase2 = DATA[kind]
    parts = {"W": W[:, LAYERS.index(layer)], "C": C, "B": phase2}
    return np.hstack([parts[letter] for letter in variant])


def training_rows(people):
    """Clips where the speaker (and the noise donor) are training people."""
    speech, swapped = DATA["speech"][0], DATA["swapped"][0]
    return (speech["person"].isin(people).to_numpy(),
            (swapped["person"].isin(people) & swapped["donor_person"].isin(people)).to_numpy())


def person_weights(person, label):
    """Every person counts the same, and both classes count the same."""
    df = pd.DataFrame({"person": person, "label": label})
    clips = df.groupby("person")["label"].transform("size")
    people = df.groupby("label")["person"].transform("nunique")
    weight = 1 / (clips * people)
    return (weight / weight.mean()).to_numpy()


def train(variant, layer, strength, people):
    a, b = training_rows(people)
    X = np.vstack([columns("speech", variant, layer)[a], columns("swapped", variant, layer)[b]])
    info = pd.concat([DATA["speech"][0][a], DATA["swapped"][0][b]])
    weight = person_weights(info["person"].to_numpy(), info["label"].to_numpy())
    model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=500))
    return model.fit(X, info["label"], logisticregression__sample_weight=weight)


def choose_settings(variant, people):
    """Try each setting on held-out TRAINING people. Test people are never used."""
    info = DATA["speech"][0]
    inside = info[info["person"].isin(people)]
    best, best_score = None, -1
    for layer in (LAYERS if "W" in variant else LAYERS[:1]):
        for strength in STRENGTHS:
            scores = []
            for held_out in person_folds(inside, seed=0):
                model = train(variant, layer, strength, sorted(set(people) - set(held_out)))
                rows = info["person"].isin(held_out).to_numpy()
                prob = model.predict_proba(columns("speech", variant, layer)[rows])[:, 1]
                test = info[rows]
                if test["label"].nunique() == 2:
                    w = person_weights(test["person"].to_numpy(), test["label"].to_numpy())
                    scores.append(roc_auc_score(test["label"], prob, sample_weight=w))
            if np.mean(scores) > best_score:
                best, best_score = (layer, strength), np.mean(scores)
    return best


def run(variant, protocol, seed, fold, test_people):
    everyone = set(DATA["speech"][0]["person"])
    people = sorted(everyone - set(test_people))
    layer, strength = choose_settings(variant, people)
    model = train(variant, layer, strength, people)
    results = []
    for kind in TEST_SETS:
        info = DATA[kind][0]
        rows = info["person"].isin(test_people)
        if kind == "swapped":
            rows &= info["donor_person"].isin(test_people)
        if rows.sum() == 0:
            continue
        out = info.loc[rows, ["file", "person", "label"]].copy()
        out["prob"] = model.predict_proba(columns(kind, variant, layer)[rows.to_numpy()])[:, 1]
        out["pred"] = (out["prob"] > 0.5).astype(int)
        results.append(out.assign(protocol=protocol, seed=seed, fold=fold, variant=variant, model="LR",
                                  test_set="silence_raw" if kind == "silence" else kind,
                                  layer=layer, strength=strength))
    return pd.concat(results)


if __name__ == "__main__":
    info = DATA["speech"][0]
    jobs = []
    for variant in ["WC", "W", "C", "B"]:
        jobs += [delayed(run)(variant, "person_cv", seed, fold, people)
                 for seed in SEEDS for fold, people in enumerate(person_folds(info, seed))]
        jobs += [delayed(run)(variant, "leave_one_out", 0, fold, [person])
                 for fold, person in enumerate(sorted(info["person"].unique()))]
    out = pd.concat(Parallel(n_jobs=6, verbose=5)(jobs), ignore_index=True)
    out.to_csv(PROJECT / "results" / "speech_model_predictions.csv.gz", index=False)
