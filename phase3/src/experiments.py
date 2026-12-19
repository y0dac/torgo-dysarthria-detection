"""
STAGE 4 - EXPERIMENTS
In : the feature tables
Out: predictions.csv - one row for every prediction every model made

A "variant" is any combination of our three changes:
  "" = Phase 2 baseline,  "P", "S", "T", "PS", "PT", "ST",  "PST" = full model
"""
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import (RANDOM_STATE, person_folds, phase2_test_sessions,
                      random_test_sessions)
from src.features import PHASE2_FEATURES, TIMING_FEATURES

ALL_VARIANTS = ["", "P", "S", "T", "PS", "PT", "ST", "PST"]
MAIN_VARIANTS = ["", "PST"]


# ================= Models: same settings as Phase 2 =================
def select_features(X, y):
    """RFECV: drop the 10 weakest features again and again, keep the best set."""
    judge = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)
    rfecv = RFECV(judge, step=10, cv=StratifiedKFold(3), scoring="f1")
    rfecv.fit(X, y)
    return X.columns[rfecv.support_]


def make_model(name):
    if name == "SVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", class_weight="balanced",
                          probability=True, random_state=RANDOM_STATE)),
        ])
    return RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                  random_state=RANDOM_STATE)


# ================= Building the train and test data =================
def get_training_data(tables, variant, group, test_groups):
    """Everything that does not belong to a test group."""
    cleaning = "new" if "P" in variant else "old"
    original = tables[f"speech_{cleaning}"]
    train = original[~original[group].isin(test_groups)]

    if "S" in variant:
        swapped = tables[f"swapped_{cleaning}"]
        # Neither the speaker nor the noise donor may come from the test groups
        is_safe = (~swapped[group].isin(test_groups)
                   & ~swapped["donor_" + group].isin(test_groups))
        train = pd.concat([train, swapped[is_safe]], ignore_index=True)

    assert not set(train[group]) & set(test_groups), "Speaker leakage!"
    return train


def get_test_sets(tables, variant, group, test_groups):
    """Three questions for every trained model."""
    cleaning = "new" if "P" in variant else "old"
    speech = tables[f"speech_{cleaning}"]
    swapped = tables[f"swapped_{cleaning}"]
    silence_raw = tables["silence_raw"]
    silence = tables[f"silence_{cleaning}"]
    return {
        # Can it detect dysarthria? (the main result)
        "speech": speech[speech[group].isin(test_groups)],
        # Does it still work when the background noise points to the wrong class?
        "swapped": swapped[swapped[group].isin(test_groups)
                           & swapped["donor_" + group].isin(test_groups)],
        # Can it guess the label from silence? (it should not)
        "silence_raw": silence_raw[silence_raw[group].isin(test_groups)],
        "silence_cleaned": silence[silence[group].isin(test_groups)],
    }


# ================= One run =================
def run_once(tables, variant, models, group, test_groups, protocol, seed, fold):
    """Train on the training groups, predict on the test groups."""
    columns = PHASE2_FEATURES + (TIMING_FEATURES if "T" in variant else [])
    train = get_training_data(tables, variant, group, test_groups)
    selected = select_features(train[columns], train["label"])

    results = []
    for name in models:
        model = make_model(name).fit(train[selected], train["label"])
        for test_name, test in get_test_sets(tables, variant, group, test_groups).items():
            if len(test) == 0:
                continue
            results.append(save_predictions(model, test, selected, {
                "protocol": protocol, "seed": seed, "fold": fold, "variant": variant or "base",
                "model": name, "test_set": test_name, "n_features": len(selected)}))
    return pd.concat(results)


def save_predictions(model, test, selected, info):
    out = test[["file", "person", "label"]].copy()
    out["pred"] = model.predict(test[selected])
    out["prob"] = model.predict_proba(test[selected])[:, 1]
    return out.assign(**info)


def run_silence_only(tables, kind, test_people, seed, fold):
    """The paper's test: TRAIN and TEST on silence. Any score above chance means
    the recording noise itself still gives the label away."""
    table = tables[f"silence_{kind}"]
    is_test = table["person"].isin(test_people)
    train, test = table[~is_test], table[is_test]
    model = make_model("SVM").fit(train[PHASE2_FEATURES], train["label"])
    return save_predictions(model, test, PHASE2_FEATURES, {
        "protocol": "silence_only", "seed": seed, "fold": fold, "variant": kind,
        "model": "SVM", "test_set": f"silence_{kind}", "n_features": 137})


# ================= All runs =================
def run_all_experiments(tables, meta, seeds):
    jobs = []

    # 1. The original Phase 2 split (some people are in both train and test)
    sessions = phase2_test_sessions(meta)
    for variant in MAIN_VARIANTS:
        jobs.append(delayed(run_once)(tables, variant, ["SVM", "RF"], "speaker_id",
                                      sessions, "phase2_split", 42, 0))

    # 2. Main result + ablation: 5 folds of people x 5 seeds
    for seed in seeds:
        for fold, test_people in enumerate(person_folds(meta, seed)):
            for variant in ALL_VARIANTS:
                models = ["SVM", "RF"] if variant in MAIN_VARIANTS else ["SVM"]
                jobs.append(delayed(run_once)(tables, variant, models, "person",
                                              test_people, "person_cv", seed, fold))
            for kind in ["raw", "old", "new"]:
                jobs.append(delayed(run_silence_only)(tables, kind, test_people, seed, fold))

    # 3. Leave one person out, as in the paper
    for fold, person in enumerate(sorted(meta["person"].unique())):
        for variant in MAIN_VARIANTS:
            jobs.append(delayed(run_once)(tables, variant, ["SVM", "RF"], "person",
                                          [person], "leave_one_out", 0, fold))

    jobs += other_session_splits(tables, meta)

    print(f"Running {len(jobs)} jobs...")
    return pd.concat(Parallel(n_jobs=-1, verbose=5)(jobs), ignore_index=True)


def other_session_splits(tables, meta, n_splits=8):
    """4. The Phase 2 kind of split, repeated with 8 other seeds."""
    return [delayed(run_once)(tables, variant, ["SVM"], "speaker_id",
                              random_test_sessions(meta, seed), "other_session_splits", seed, 0)
            for seed in range(n_splits) for variant in MAIN_VARIANTS]
