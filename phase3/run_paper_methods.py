"""Runs four of the paper's methods on our clips, folds and test sets."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import PROJECT, SEEDS, person_folds
from src.paper_methods import handmade_features, wav2vec2_embeddings

FEATURES = PROJECT / "features"
TEST_SETS = ["speech", "swapped", "silence"]
METHODS = ["openSMILE", "MFCC", "sparsity", "wav2vec2"]


def build_features(kind):
    path = FEATURES / f"paper_{kind}.npz"
    if path.exists():
        return
    rows = pd.read_csv(FEATURES / f"w2v_{kind}.csv").to_dict("records")
    parts = Parallel(n_jobs=8)(delayed(handmade_features)(row, kind) for row in rows)
    smile, mfcc, sparse = (np.stack(p) for p in zip(*parts))
    np.savez(path, openSMILE=smile, MFCC=mfcc, sparsity=sparse, wav2vec2=wav2vec2_embeddings(rows, kind))
    print(kind, smile.shape, mfcc.shape, sparse.shape, flush=True)


def fit_svm(X, y, seed, use_pca):
    """Grid search on a random 10% of the clips, as in the paper."""
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_fit)
    pca = PCA(0.95, svd_solver="covariance_eigh").fit(scaler.transform(X_fit)) if use_pca else None

    def prepare(data):
        data = scaler.transform(data)
        return pca.transform(data) if use_pca else data

    A, V = prepare(X_fit), prepare(X_val)
    models = [SVC(C=C, gamma=gamma, cache_size=1000).fit(A, y_fit) for C in [10, 1e4] for gamma in [1e-4, 1e-1]]
    best = max(models, key=lambda m: m.score(V, y_val))
    # Turns the SVM's distance into a probability. Only the score is affected, not the decision.
    to_prob = LogisticRegression().fit(best.decision_function(V)[:, None], y_val)

    def predict(data):
        distance = best.decision_function(prepare(data))
        return to_prob.predict_proba(distance[:, None])[:, 1], (distance > 0).astype(int)
    return predict


def fit_mlp(X, y, seed, epochs=20):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    X_fit, _, y_fit, _ = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=y)
    X_fit, y_fit = torch.tensor(X_fit), torch.tensor(y_fit)
    model = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2))
    steps = epochs * int(np.ceil(len(X_fit) / 128))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    warm_up = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / (0.1 * steps), (steps - i) / (0.9 * steps)))
    for _ in range(epochs):
        for batch in torch.randperm(len(X_fit)).split(128):
            loss = torch.nn.functional.cross_entropy(model(X_fit[batch]), y_fit[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            warm_up.step()

    def predict(data):
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor(data)), dim=1)[:, 1].numpy()
        return prob, (prob > 0.5).astype(int)
    return predict


def run(method, protocol, seed, fold, test_people):
    info = {kind: pd.read_csv(FEATURES / f"w2v_{kind}.csv") for kind in TEST_SETS}
    X = {kind: np.load(FEATURES / f"paper_{kind}.npz")[method] for kind in TEST_SETS}
    train = ~info["speech"]["person"].isin(test_people).to_numpy()
    y = info["speech"]["label"].to_numpy()[train]
    if method == "wav2vec2":
        predict = fit_mlp(X["speech"][train], y, seed)
    else:
        predict = fit_svm(X["speech"][train], y, seed, use_pca=method == "openSMILE")
    results = []
    for kind in TEST_SETS:
        rows = info[kind]["person"].isin(test_people)
        if kind == "swapped":
            rows &= info[kind]["donor_person"].isin(test_people)
        if rows.sum() == 0:
            continue
        out = info[kind].loc[rows, ["file", "person", "label"]].copy()
        out["prob"], out["pred"] = predict(X[kind][rows.to_numpy()])
        results.append(out.assign(protocol=protocol, seed=seed, fold=fold, variant=method, model="paper",
                                  test_set="silence_raw" if kind == "silence" else kind))
    return pd.concat(results)


if __name__ == "__main__":
    for kind in TEST_SETS:
        build_features(kind)
    info = pd.read_csv(FEATURES / "w2v_speech.csv")
    jobs = []
    for method in METHODS:
        jobs += [delayed(run)(method, "person_cv", seed, fold, people)
                 for seed in SEEDS for fold, people in enumerate(person_folds(info, seed))]
        jobs += [delayed(run)(method, "leave_one_out", seed, fold, [person])
                 for seed in range(3) for fold, person in enumerate(sorted(info["person"].unique()))]
    out = pd.concat(Parallel(n_jobs=5, verbose=5)(jobs), ignore_index=True)
    out.to_csv(PROJECT / "results" / "paper_methods_predictions.csv.gz", index=False)
