"""Extracts the wav2vec2 features once and saves them in features/."""
import numpy as np
import pandas as pd
from src.data import PROJECT
from src.speech_model import extract

COLUMNS = ["file", "person", "label", "donor_file", "donor_person", "snr_db"]
# Same clips and same noise donors as the earlier experiments
for kind, source in [("speech", "speech_old"), ("swapped", "swapped_old"), ("silence", "silence_raw")]:
    table = pd.read_csv(PROJECT / "features" / f"{source}.csv", usecols=COLUMNS)
    W, C, kept = extract(table.to_dict("records"), kind)
    np.savez(PROJECT / "features" / f"w2v_{kind}.npz", W=W, C=C)
    pd.DataFrame(kept).to_csv(PROJECT / "features" / f"w2v_{kind}.csv", index=False)
    print(kind, len(table), "->", len(kept), "finite:", np.isfinite(W).all() and np.isfinite(C).all(), flush=True)
