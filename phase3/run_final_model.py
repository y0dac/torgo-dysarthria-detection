"""Final experiment: the paper's wav2vec2 method and WavLM, each with and without our noise swap.
Design and claims: SPEECH_MODEL_DESIGN.md. Run run_paper_methods.py first."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_paper_methods import FEATURES, TEST_SETS, fit_mlp
from src.data import PROJECT, SEEDS, person_folds
from src.paper_methods import wavlm_embeddings

MODELS = ["paper", "paper+S", "WavLM", "WavLM+S"]


def build_features(kind):
    path = FEATURES / f"wavlm_{kind}.npy"
    if not path.exists():
        rows = pd.read_csv(FEATURES / f"w2v_{kind}.csv").to_dict("records")
        np.save(path, wavlm_embeddings(rows, kind))
        print(kind, "done", flush=True)


def load(model, kind):
    if model.startswith("paper"):
        return np.load(FEATURES / f"paper_{kind}.npz")["wav2vec2"]
    return np.load(FEATURES / f"wavlm_{kind}.npy", mmap_mode="r")


def fit_wavlm(X, y):
    """One classifier per layer. Their probabilities are averaged, so no layer is picked."""
    models = [make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000))
              .fit(X[:, layer], y) for layer in range(X.shape[1])]

    def predict(data):
        prob = np.mean([m.predict_proba(data[:, layer])[:, 1] for layer, m in enumerate(models)], axis=0)
        return prob, (prob > 0.5).astype(int)
    return predict


def run(model, protocol, seed, fold, test_people):
    info = {kind: pd.read_csv(FEATURES / f"w2v_{kind}.csv") for kind in TEST_SETS}
    is_test = {kind: info[kind]["person"].isin(test_people).to_numpy() for kind in TEST_SETS}
    donor_is_test = info["swapped"]["donor_person"].isin(test_people).to_numpy()

    X = load(model, "speech")[~is_test["speech"]]
    y = info["speech"]["label"].to_numpy()[~is_test["speech"]]
    if model.endswith("+S"):
        # Neither the speaker nor the noise donor may be a test person
        safe = ~is_test["swapped"] & ~donor_is_test
        X = np.concatenate([X, load(model, "swapped")[safe]])
        y = np.concatenate([y, info["swapped"]["label"].to_numpy()[safe]])
    predict = fit_mlp(X, y, seed) if model.startswith("paper") else fit_wavlm(X, y)

    results = []
    for kind in TEST_SETS:
        rows = is_test[kind] & donor_is_test if kind == "swapped" else is_test[kind]
        if rows.sum() == 0:
            continue
        out = info[kind].loc[rows, ["file", "person", "label"]].copy()
        out["prob"], out["pred"] = predict(load(model, kind)[rows])
        results.append(out.assign(protocol=protocol, seed=seed, fold=fold, variant=model, model="final",
                                  test_set="silence_raw" if kind == "silence" else kind))
    return pd.concat(results)


if __name__ == "__main__":
    for kind in TEST_SETS:
        build_features(kind)
    info = pd.read_csv(FEATURES / "w2v_speech.csv")
    people = sorted(info["person"].unique())
    folds = [(seed, fold, test) for seed in SEEDS for fold, test in enumerate(person_folds(info, seed))]
    labels = info.drop_duplicates("person").set_index("person")["label"]
    assert len(folds) == 25 and all(labels[test].nunique() == 2 for _, _, test in folds)

    jobs = []
    for model in MODELS:
        jobs += [delayed(run)(model, "person_cv", seed, fold, test) for seed, fold, test in folds]
        # WavLM has no randomness; the paper's network is trained with 3 seeds, as in the paper
        for seed in range(3 if model.startswith("paper") else 1):
            jobs += [delayed(run)(model, "leave_one_out", seed, fold, [person]) for fold, person in enumerate(people)]
    out = pd.concat(Parallel(n_jobs=4, verbose=5)(jobs), ignore_index=True)
    out.to_csv(PROJECT / "results" / "final_model_predictions.csv.gz", index=False)
