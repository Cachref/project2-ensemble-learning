#!/usr/bin/env python3
"""
Week 12/13: robustness of the models (tabular data).

Three stress tests, same splits and preprocessing as reproduce_ensembles.py:
  train_fraction  train on 25 / 50 / 75 / 100 % of the training rows (test set unchanged)
  label_noise     flip 0 / 5 / 10 / 20 / 30 % of the TRAINING labels to a random other class (test labels clean)
  feature_noise   add Gaussian noise (0 / 0.25 / 0.5 / 1.0 standard deviations) to the TEST features of a model
                  trained on clean data (simulates measurement error / distribution shift)

Models use FIXED hyperparameters (no tuning inside the stress tests, so the comparison isolates robustness):
extra_trees, random_forest, lightgbm, mlp (5 tuned-style MLPs averaged), classical_stacking, logistic_regression.

Usage:
  python week12_robustness.py --dataset D16 --derm-path dermatology.data --seeds 5 --out robustness_d16
  python week12_robustness.py --dataset D15 --ham-path HAM10000_metadata.csv --ham-features clinical \
         --group-split --models extra_trees lightgbm logistic_regression --seeds 3 --out robustness_d15
"""
import argparse, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.ensemble import (BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
import reproduce_ensembles as R

warnings.filterwarnings("ignore")

FRACTIONS = [0.25, 0.5, 0.75, 1.0]
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
FEATURE_SIGMAS = [0.0, 0.25, 0.5, 1.0]


def make_model(name, seed):
    if name == "extra_trees":
        return ExtraTreesClassifier(300, random_state=seed, n_jobs=2)
    if name == "random_forest":
        return RandomForestClassifier(300, random_state=seed, n_jobs=2)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                              random_state=seed, verbose=-1, n_jobs=2)
    if name == "mlp":
        base = MLPClassifier((64, 32), alpha=0.01, solver="lbfgs", max_iter=2000, random_state=seed)
        return BaggingClassifier(estimator=base, n_estimators=5, bootstrap=False, random_state=seed)
    if name == "classical_stacking":
        return StackingClassifier(
            [("rf", RandomForestClassifier(100, random_state=seed, n_jobs=2)),
             ("svc", SVC(probability=True, random_state=seed)), ("knn", KNeighborsClassifier())],
            final_estimator=LogisticRegression(max_iter=3000), cv=5)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000)
    raise ValueError(name)


def flip_labels(y, p, k, rng):
    y = y.copy()
    idx = np.where(rng.random(len(y)) < p)[0]
    y[idx] = (y[idx] + rng.integers(1, k, size=len(idx))) % k  # always a different class
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["D16", "D15"], default="D16")
    ap.add_argument("--derm-path")
    ap.add_argument("--ham-path")
    ap.add_argument("--ham-features", choices=list(R.HAM_FEATURES), default="clinical")
    ap.add_argument("--group-split", action="store_true")
    ap.add_argument("--models", nargs="+", default=["extra_trees", "random_forest", "lightgbm", "mlp",
                                                    "classical_stacking", "logistic_regression"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="robustness")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.dataset == "D16":
        X, y, groups = R.load_derm(a.derm_path)
    else:
        X, y, groups = R.load_ham(a.ham_path, a.ham_features)
        groups = groups if a.group_split else None
    yv = LabelEncoder().fit_transform(y)
    k = len(np.unique(yv))
    rows = []

    for seed in range(a.seeds):
        if groups is not None:
            tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, yv, groups))
        else:
            tr, te = train_test_split(np.arange(len(yv)), test_size=0.2, stratify=yv, random_state=seed)
        pp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(X.iloc[tr])
        Xtr, Xte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
        ytr, yte = yv[tr], yv[te]

        def score(model, Xt):
            pred = model.predict(Xt)
            return dict(accuracy=accuracy_score(yte, pred), balanced_accuracy=balanced_accuracy_score(yte, pred),
                        f1_macro=f1_score(yte, pred, average="macro", zero_division=0))

        for name in a.models:
            rng = np.random.default_rng(seed)
            base = make_model(name, seed).fit(Xtr, ytr)
            s0 = score(base, Xte)
            for exp, level in [("train_fraction", 1.0), ("label_noise", 0.0), ("feature_noise", 0.0)]:
                rows.append(dict(experiment=exp, level=level, model=name, seed=seed, **s0))
            for sigma in FEATURE_SIGMAS[1:]:
                rows.append(dict(experiment="feature_noise", level=sigma, model=name, seed=seed,
                                 **score(base, Xte + rng.normal(0, sigma, Xte.shape))))
            for f in FRACTIONS[:-1]:
                sub, _ = train_test_split(np.arange(len(ytr)), train_size=f, stratify=ytr, random_state=seed)
                rows.append(dict(experiment="train_fraction", level=f, model=name, seed=seed,
                                 **score(make_model(name, seed).fit(Xtr[sub], ytr[sub]), Xte)))
            for p in NOISE_LEVELS[1:]:
                rows.append(dict(experiment="label_noise", level=p, model=name, seed=seed,
                                 **score(make_model(name, seed).fit(Xtr, flip_labels(ytr, p, k, rng)), Xte)))
            print(f"seed {seed} {name:20s} clean accuracy {s0['accuracy']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"{a.dataset}_robustness_raw.csv"), index=False)
    metrics = ["accuracy", "f1_macro"]
    for exp in ["train_fraction", "label_noise", "feature_noise"]:
        for m in metrics:
            t = (df[df.experiment == exp].pivot_table(index="model", columns="level", values=m) * 100).round(1)
            print(f"\n=== {exp}: {m} (%, mean over {a.seeds} seeds) ===\n{t.to_string()}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for j, exp in enumerate(["train_fraction", "label_noise", "feature_noise"]):
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            for name in a.models:
                d = df[(df.experiment == exp) & (df.model == name)].groupby("level")[m].agg(["mean", "std"]) * 100
                ax.errorbar(d.index, d["mean"], yerr=d["std"], marker="o", capsize=2, label=name)
            ax.set_title(exp); ax.set_ylabel(f"{m} (%)"); ax.set_xlabel("level")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{a.dataset}_robustness.png"), dpi=150)
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
