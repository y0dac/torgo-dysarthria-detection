"""
STAGE 1 - DATA
In : the TORGO .wav files
Out: a metadata table (one row per clip) and the train/test splits
"""
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---------------- Settings for the whole project ----------------
RANDOM_STATE = 42
SAMPLE_RATE = 16000
MIC = "head"                  # main track: head-mounted microphone
SEEDS = [0, 1, 2, 3, 4]       # 5 seeds x 5 folds = 25 runs
N_FOLDS = 5

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "data" / "torgo"
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/pranaykoppula/torgo-audio"


def download_dataset():
    """Download and unzip TORGO (1.4 GB). Skipped if it is already there."""
    if DATA_DIR.exists():
        return
    DATA_DIR.parent.mkdir(exist_ok=True)
    zip_path = DATA_DIR.parent / "torgo.zip"
    subprocess.run(["curl", "-L", "--fail", "-o", str(zip_path), DATA_URL], check=True)
    subprocess.run(["unzip", "-q", str(zip_path), "-d", str(DATA_DIR)], check=True)


def load_metadata(mic=MIC):
    """One row per clip. Labels and IDs come from the folder names, as in Phase 2."""
    rows = []
    for path in sorted(DATA_DIR.rglob("*.wav")):
        group_folder = path.parts[-3]      # e.g. "F_Dys"
        speaker_folder = path.parts[-2]    # e.g. "wav_headMic_F03S02"
        if f"{mic}Mic" not in speaker_folder:
            continue
        speaker_id = speaker_folder.split("_")[-1]
        rows.append({
            "file": str(path.relative_to(DATA_DIR)),
            "speaker_id": speaker_id,                  # person + session, e.g. F03S02
            "person": get_person(speaker_id),          # person only,      e.g. F03
            "label": 1 if "Dys" in group_folder else 0,
        })
    return pd.DataFrame(rows)


def get_person(speaker_id):
    """F03S02 and F03S03 are the same person (F03) recorded on two days."""
    return re.match(r"[FM]C?\d\d", speaker_id).group()


# ---------------- Splits: each returns the list of TEST groups ----------------
def phase2_test_sessions(meta):
    """The exact Phase 2 split: 20% of the sessions, seed 42."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(splitter.split(meta, meta["label"], groups=meta["speaker_id"]))
    return sorted(meta["speaker_id"].iloc[test_idx].unique())


def random_test_sessions(meta, seed):
    """Like the Phase 2 split, but with other seeds. Shows how much luck one split holds."""
    sessions = meta.drop_duplicates("speaker_id")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, test_idx = next(splitter.split(sessions, sessions["label"], groups=sessions["speaker_id"]))
    return sorted(sessions["speaker_id"].iloc[test_idx])


def person_folds(meta, seed):
    """5 folds of people. Each class is shuffled and dealt out separately,
    so every fold tests on both dysarthric and control people."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(N_FOLDS)]
    for label in [0, 1]:
        people = sorted(meta.loc[meta["label"] == label, "person"].unique())
        rng.shuffle(people)
        for i, person in enumerate(people):
            folds[i % N_FOLDS].append(person)
    return folds
