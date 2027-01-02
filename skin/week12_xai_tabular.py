#!/usr/bin/env python3
"""
Week 12, XAI (tabular): do the paper-style D15 scores come from the identifier columns?

Two complementary explanation methods on the HAM10000 metadata:
  1. Feature-set ablation: refit the same model with columns removed (or only the IDs) under two
     evaluation protocols - random split (paper-style) and lesion-grouped split (leak-free).
     If lesion_id / image_id carry the signal, 'ids_only' beats the majority baseline under the random
     split and collapses under the grouped split.
  2. Permutation importance on the test rows (drop in balanced accuracy when one column is shuffled).

Usage:
  python week12_xai_tabular.py --ham-path HAM10000_metadata.csv --seeds 3 --out week12_xai
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import reproduce_ensembles as R

ALL = R.HAM_FEATURES["paper_guess"]  # lesion_id, image_id, dx_type, age, sex, localization
FEATURE_SETS = {
    "all6": ALL,
    "no_ids": ["dx_type", "age", "sex", "localization"],
    "ids_only": ["lesion_id", "image_id"],
    "no_lesion_id": [c for c in ALL if c != "lesion_id"],
    "no_image_id": [c for c in ALL if c != "image_id"],
    "no_dx_type": [c for c in ALL if c != "dx_type"],
    "clinical3": ["age", "sex", "localization"],
}
MODELS = {
    "extra_trees": lambda s: ExtraTreesClassifier(300, random_state=s, n_jobs=2),
    "random_subspace": lambda s: BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=s), n_estimators=200, bootstrap=False,
        max_features=0.5, random_state=s, n_jobs=2),
}


def split(y, groups, mode, seed):
    idx = np.arange(len(y))
    if mode == "random":
        return train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    return next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(idx, y, groups))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-path", default="HAM10000_metadata.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="week12_xai")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X, y_raw, groups = R.load_ham(a.ham_path, "paper_guess")
    y = LabelEncoder().fit_transform(y_raw)
    print(f"{len(y)} rows; majority-class accuracy {np.bincount(y).max() / len(y):.3f}")

    rows, imps = [], []
    for seed in range(a.seeds):
        for mode in ["random", "grouped"]:
            tr, te = split(y, groups, mode, seed)
            for fs, cols in FEATURE_SETS.items():
                imp = SimpleImputer(strategy="median").fit(X.iloc[tr][cols])
                Xtr, Xte = imp.transform(X.iloc[tr][cols]), imp.transform(X.iloc[te][cols])
                for mname, make in MODELS.items():
                    model = make(seed).fit(Xtr, y[tr])
                    pred = model.predict(Xte)
                    rows.append(dict(split=mode, model=mname, features=fs, seed=seed,
                                     accuracy=accuracy_score(y[te], pred),
                                     balanced_accuracy=balanced_accuracy_score(y[te], pred),
                                     f1_macro=f1_score(y[te], pred, average="macro", zero_division=0)))
                    if fs == "all6" and mname == "extra_trees":
                        pi = permutation_importance(model, Xte, y[te], scoring="balanced_accuracy",
                                                    n_repeats=10, random_state=seed)
                        imps.append(pd.DataFrame({"split": mode, "feature": cols, "seed": seed,
                                                  "importance": pi.importances_mean}))
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "ablation_raw.csv"), index=False)
    cols = ["accuracy", "balanced_accuracy", "f1_macro"]
    d2 = df.copy()
    d2[cols] = d2[cols] * 100
    g = d2.groupby(["split", "model", "features"])[cols]
    summ = g.mean().round(1).astype(str)
    if a.seeds > 1:
        summ = summ + " ± " + g.std().round(1).astype(str)
    summ.to_csv(os.path.join(a.out, "ablation_summary.csv"))
    order = list(FEATURE_SETS)
    for (mode, mname), part in summ.groupby(level=[0, 1]):
        print(f"\n=== {mname}, {mode} split (% ; mean ± std over {a.seeds} seeds) ===")
        print(part.droplevel([0, 1]).loc[order].to_string())

    imp = pd.concat(imps).groupby(["split", "feature"])["importance"].mean().mul(100).round(2)
    imp.to_csv(os.path.join(a.out, "permutation_importance.csv"))
    print("\n=== Permutation importance, extra_trees, all 6 features "
          "(drop in balanced accuracy, percentage points) ===")
    print(imp.unstack("split").loc[ALL].to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, mode in zip(axes, ["random", "grouped"]):
        s = imp.xs(mode, level="split").loc[ALL]
        ax.barh(s.index[::-1], s.values[::-1], color="tab:blue" if mode == "random" else "tab:orange")
        ax.set_title(f"{mode} split"); ax.set_xlabel("drop in balanced accuracy (pp) when shuffled")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "permutation_importance.png"), dpi=150)
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
