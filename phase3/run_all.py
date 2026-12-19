"""
Runs the whole project: data -> features -> experiments -> tables and figures.

    python run_all.py           full run
    python run_all.py --quick   small test run (a few clips per session, 1 seed)
"""
import os
import sys
import warnings

# One thread per process: we already run many processes in parallel
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[name] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

from src.data import PROJECT, SEEDS, download_dataset, load_metadata
from src.experiments import run_all_experiments
from src.features import (build_background_table, build_feature_table,
                          choose_noise_donors, measure_silence)
from src.report import make_report


def build_all_tables(meta, folder):
    """old = Phase 2 denoising, new = our denoising (P), swapped = noise swap (S)."""
    return {
        "speech_old": build_feature_table(meta, folder / "speech_old.csv", real_noise=False),
        "speech_new": build_feature_table(meta, folder / "speech_new.csv", real_noise=True),
        "swapped_old": build_feature_table(meta, folder / "swapped_old.csv", real_noise=False, swap=True),
        "swapped_new": build_feature_table(meta, folder / "swapped_new.csv", real_noise=True, swap=True),
        "silence_raw": build_feature_table(meta, folder / "silence_raw.csv", real_noise=None, part="silence"),
        "silence_old": build_feature_table(meta, folder / "silence_old.csv", real_noise=False, part="silence"),
        "silence_new": build_feature_table(meta, folder / "silence_new.csv", real_noise=True, part="silence"),
    }


def main(quick):
    suffix = "_quick" if quick else ""
    features_folder = PROJECT / f"features{suffix}"
    results_folder = PROJECT / f"results{suffix}"
    features_folder.mkdir(exist_ok=True)
    results_folder.mkdir(exist_ok=True)

    download_dataset()
    meta = load_metadata()
    if quick:
        meta = meta.groupby("speaker_id").head(8).reset_index(drop=True)
    meta = choose_noise_donors(measure_silence(meta))

    tables = build_all_tables(meta, features_folder)
    predictions = run_all_experiments(tables, meta, seeds=SEEDS[:1] if quick else SEEDS)
    predictions.to_csv(results_folder / "predictions.csv.gz", index=False)

    background = build_background_table(meta, features_folder / "background.csv")
    summary = make_report(predictions, background, results_folder)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
