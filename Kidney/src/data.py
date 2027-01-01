"""Load the three kidney datasets cited by Mahajan et al. (2024)."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data_raw"
FILES = {
    "D12": ("kidney_disease.csv", "classification", "id"),
    "D13": ("new_model.csv", "Class", None),
    "D14": ("kidney-stone-dataset.csv", "target", "Unnamed: 0"),
}


def load(name):
    filename, target, identifier = FILES[name]
    X = pd.read_csv(RAW / filename)
    y = X.pop(target)
    if identifier is not None:
        X = X.drop(columns=identifier)
    if name == "D12":
        y = y.str.strip().str.lower().map({"ckd": 1, "notckd": 0})
        for column in X.select_dtypes(include=["object", "string"]):
            cleaned = X[column].str.strip().str.lower().replace({"?": np.nan, "": np.nan})
            X[column] = cleaned.astype(object).where(cleaned.notna(), np.nan)
        for column in ["pcv", "wc", "rc"]:
            X[column] = pd.to_numeric(X[column], errors="raise")
    if y.isna().any() or set(y) != {0, 1}:
        raise ValueError(f"{name} has missing or unexpected labels")
    return X, y.astype(int), {"filename": filename}


def dedup(X, y):
    """Leakage-safe version of a dataset.

    1. drop exact duplicate rows (features + label), keeping the first copy;
    2. drop every row whose feature vector appears with *conflicting* labels
       (these are label noise and cannot be learned or evaluated fairly).
    Returns (X, y, info) with info counting what was removed.
    """
    full = X.assign(_y=y.values)
    n0 = len(full)
    full = full.drop_duplicates()
    n1 = len(full)
    feat_dup = full.drop(columns="_y").duplicated(keep=False)
    full = full[~feat_dup]
    n2 = len(full)
    full = full.reset_index(drop=True)
    y2 = full.pop("_y").astype(int)
    return full, y2, {"n_raw": n0, "n_after_exact_dedup": n1, "n_final": n2,
                      "removed_exact_dups": n0 - n1, "removed_conflicting": n1 - n2}
