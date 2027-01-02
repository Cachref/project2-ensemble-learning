#!/usr/bin/env python3
"""
Week 12: boost the Week-11 ANN (the MLP on the tabular datasets).

Why the Week-11 MLP was weak (hypothesis, tested here): reproduce_ensembles.py used scikit-learn's
MLPClassifier with early_stopping=True, which sets 10% of the TRAINING rows aside to decide when to stop.
On D16 that is about 29 patients, so the stopping point (and the whole model) is very noisy.

Models, all on exactly the same splits and preprocessing as reproduce_ensembles.py (so the test rows
are identical to the ensemble results of the same seed and the comparison is paired):
  mlp_week11_rerun    the Week-11 MLP, rebuilt (sanity check: should reproduce the Week-11 numbers)
  mlp_lbfgs_tuned     no early stopping, L-BFGS solver, grid over architecture / L2 strength / activation,
                      chosen by inner cross-validation on macro-F1 (training rows only)
  mlp_seed_ensemble   N copies of the tuned MLP with different initialisations, probabilities averaged

If --compare-raw is given, the existing ensemble results are merged into <dataset>_merged_raw_results.csv so
that stats_tests.py can test the MLP variants against them.

Usage:
  python week12_mlp_boost.py --dataset D16 --derm-path dermatology.data --seeds 10 \
         --compare-raw results_d16_10seeds/D16_raw_results.csv --out mlp_boost_d16
  python stats_tests.py mlp_boost_d16/D16_merged_raw_results.csv --metric f1 --exclude soft_voting
  python week12_mlp_boost.py --dataset D15 --ham-path HAM10000_metadata.csv --ham-features clinical \
         --group-split --grid small --seeds 3 --out mlp_boost_d15
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
import reproduce_ensembles as R

warnings.filterwarnings("ignore")

GRIDS = {
    "full": {"hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
             "alpha": [1e-3, 1e-2, 1e-1, 1.0], "activation": ["relu", "tanh"]},
    "small": {"hidden_layer_sizes": [(64,), (64, 32)], "alpha": [1e-2, 1e-1], "activation": ["relu"]},
}
COLS = ["accuracy", "f1", "f1_macro", "auc", "auprc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["D16", "D15"], default="D16")
    ap.add_argument("--derm-path")
    ap.add_argument("--ham-path")
    ap.add_argument("--ham-features", choices=list(R.HAM_FEATURES), default="clinical")
    ap.add_argument("--group-split", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--grid", choices=list(GRIDS), default="full")
    ap.add_argument("--members", type=int, default=10, help="networks in the seed ensemble")
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--compare-raw", help="raw_results.csv of the ensemble models (same seeds)")
    ap.add_argument("--out", default="mlp_boost")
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
        # identical to reproduce_ensembles.run()
        if groups is not None:
            tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, yv, groups))
        else:
            tr, te = train_test_split(np.arange(len(yv)), test_size=0.2, stratify=yv, random_state=seed)
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], yv[tr], yv[te]
        pp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(Xtr)
        Xtr_s, Xte_s = pp.transform(Xtr), pp.transform(Xte)
        if groups is not None:
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                         .split(Xtr_s, ytr, groups.iloc[tr]))
        else:
            inner = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr_s, ytr))

        def record(name, model, t0, params=""):
            s, pred = R.score(model, Xte_s, yte, k, "weighted")
            s["f1_macro"] = f1_score(yte, pred, average="macro", zero_division=0)
            rows.append(dict(dataset=a.dataset, model=name, seed=seed, fit_s=time.time() - t0,
                             params=str(params), **s))
            print(f"seed {seed} {name:19s} acc={s['accuracy']:.3f} f1={s['f1']:.3f} "
                  f"f1_macro={s['f1_macro']:.3f} auc={s['auc']:.3f} auprc={s['auprc']:.3f} "
                  f"({time.time() - t0:.0f}s) {params}", flush=True)

        # 1. the Week-11 MLP, exactly as built there
        t0 = time.time()
        est, grid = R.make_models(seed, inner, False)["mlp"]
        m1 = GridSearchCV(est, grid, cv=inner, scoring="accuracy", n_jobs=1).fit(Xtr_s, ytr)
        record("mlp_week11_rerun", m1, t0, m1.best_params_)

        # 2. no early stopping, L-BFGS, tuned on macro-F1 by inner CV
        t0 = time.time()
        base = MLPClassifier(solver="lbfgs", max_iter=a.max_iter, random_state=seed)
        m2 = GridSearchCV(base, GRIDS[a.grid], cv=inner, scoring="f1_macro", n_jobs=1).fit(Xtr_s, ytr)
        record("mlp_lbfgs_tuned", m2, t0, m2.best_params_)

        # 3. several initialisations of the tuned network, probabilities averaged
        t0 = time.time()
        m3 = BaggingClassifier(estimator=clone(m2.best_estimator_), n_estimators=a.members,
                               bootstrap=False, max_samples=1.0, random_state=seed).fit(Xtr_s, ytr)
        record("mlp_seed_ensemble", m3, t0, f"{a.members} members")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"{a.dataset}_mlp_raw.csv"), index=False)
    d2 = df.copy()
    d2[COLS] = d2[COLS] * 100
    g = d2.groupby("model")[COLS + ["fit_s"]]
    summ = g.mean().round(1).astype(str)
    if a.seeds > 1:
        summ = summ + " ± " + g.std().round(1).astype(str)
    summ.to_csv(os.path.join(a.out, f"{a.dataset}_mlp_summary.csv"))
    print(f"\n=== mean ± std over {a.seeds} seeds (% ; weighted precision-type metrics as in Week 11; "
          f"fit_s in s) ===")
    print(summ.to_string())

    if a.compare_raw:
        old = pd.read_csv(a.compare_raw)
        old = old[old["seed"] < a.seeds]
        if "mlp" in set(old["model"]):
            w11 = old[old.model == "mlp"].set_index("seed")["accuracy"]
            new = df[df.model == "mlp_week11_rerun"].set_index("seed")["accuracy"]
            same = np.allclose(w11.reindex(new.index).values, new.values, atol=1e-9)
            print(f"\nSanity check, Week-11 MLP rebuilt vs saved results, identical accuracies per seed: {same}")
            old = old[old.model != "mlp"]  # replaced by the rerun, so it is not counted twice
        merged = pd.concat([old, df.drop(columns=["params"])], ignore_index=True)
        path = os.path.join(a.out, f"{a.dataset}_merged_raw_results.csv")
        merged.to_csv(path, index=False)
        piv = merged.pivot(index="seed", columns="model", values="f1")  # weighted F1, as in the stats script
        for variant in ["mlp_lbfgs_tuned", "mlp_seed_ensemble"]:
            for rival in ["extra_trees", "catboost", "random_forest", "lightgbm"]:
                if rival in piv.columns:
                    d = (piv[variant] - piv[rival]) * 100
                    print(f"weighted F1, {variant} minus {rival}: mean {d.mean():+.2f} pp, better in "
                          f"{(d > 0).sum()} of {len(d)} seeds")
        print(f"\nMerged results for statistical tests: {path}\n"
              f"Next: python stats_tests.py {path} --metric f1 --exclude soft_voting")
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
