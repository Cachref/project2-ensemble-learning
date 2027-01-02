#!/usr/bin/env python3
"""
Week 12, step 2: does the way we tune hyperparameters matter?

Compares, with the SAME number of evaluations per model:
  default  - library defaults, no tuning
  grid     - 3 values per parameter, full grid (visited in random order)
  random   - random search
  optuna   - Bayesian optimisation (TPE sampler)

Tuning objective defaults to macro-F1 (accuracy rewards predicting the majority class on
imbalanced data such as D15). Reports test metrics, best CV score, and time.

Usage (from the project folder, with the .venv python):
  python week12_tuning.py --dataset D16 --derm-path dermatology.data --seeds 3
  python week12_tuning.py --dataset D15 --ham-path HAM10000_metadata.csv --ham-features clinical --group-split --seeds 2
"""
import argparse, itertools, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
import reproduce_ensembles as R

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# (name, kind, low, high, log-scale)
SPACES = {
    "random_forest": (
        lambda s: RandomForestClassifier(random_state=s, n_jobs=2),
        [("n_estimators", "int", 50, 300, False), ("max_depth", "int", 3, 20, False),
         ("min_samples_leaf", "int", 1, 10, True)]),
    "random_subspace": (
        lambda s: BaggingClassifier(estimator=DecisionTreeClassifier(random_state=s), n_estimators=100,
                                    bootstrap=False, random_state=s),
        [("max_features", "float", 0.1, 1.0, False), ("n_estimators", "int", 50, 300, False),
         ("estimator__max_depth", "int", 3, 20, False)]),
    "lightgbm": (
        lambda s: LGBMClassifier(random_state=s, verbose=-1, n_jobs=2),
        [("n_estimators", "int", 50, 300, False), ("learning_rate", "float", 0.01, 0.3, True),
         ("num_leaves", "int", 4, 64, True)]),
}


def grid_points(specs):
    levels = []
    for _, kind, lo, hi, log in specs:
        mid = np.sqrt(lo * hi) if log else (lo + hi) / 2
        vals = [lo, mid, hi]
        levels.append(sorted({int(round(v)) for v in vals}) if kind == "int" else [float(v) for v in vals])
    return [dict(zip([s[0] for s in specs], combo)) for combo in itertools.product(*levels)]


def random_point(specs, rng):
    p = {}
    for name, kind, lo, hi, log in specs:
        v = np.exp(rng.uniform(np.log(lo), np.log(hi))) if log else rng.uniform(lo, hi)
        p[name] = int(round(v)) if kind == "int" else float(v)
    return p


def run_search(method, specs, objective, n, seed):
    """Returns [(params, cv_score), ...] in evaluation order."""
    rng = np.random.default_rng(seed)
    if method == "grid":
        pts = grid_points(specs)
        rng.shuffle(pts)  # random visiting order, so the 'best so far' curve is fair
        return [(p, objective(p)) for p in pts]
    if method == "random":
        return [(p, objective(p)) for p in (random_point(specs, rng) for _ in range(n))]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

    def obj(trial):
        p = {}
        for name, kind, lo, hi, log in specs:
            p[name] = (trial.suggest_int(name, lo, hi, log=log) if kind == "int"
                       else trial.suggest_float(name, lo, hi, log=log))
        return objective(p)

    study.optimize(obj, n_trials=n)
    return [(t.params, t.value) for t in study.trials]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["D15", "D16", "demo"], default="D16")
    ap.add_argument("--derm-path")
    ap.add_argument("--ham-path")
    ap.add_argument("--ham-features", choices=list(R.HAM_FEATURES), default="clinical")
    ap.add_argument("--group-split", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(SPACES), choices=list(SPACES))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cv", type=int, default=3, help="inner CV folds")
    ap.add_argument("--scoring", default="f1_macro", help="tuning objective (sklearn scorer name)")
    ap.add_argument("--out", default="week12_tuning")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.dataset == "D16":
        X, y, groups = R.load_derm(a.derm_path)
    elif a.dataset == "D15":
        X, y, groups = R.load_ham(a.ham_path, a.ham_features)
        groups = groups if a.group_split else None
    else:
        X, y, groups = R.load_demo()
    yv = LabelEncoder().fit_transform(y)
    k = len(np.unique(yv))

    rows, curves = [], {}
    for seed in range(a.seeds):
        if groups is not None:
            tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, yv, groups))
        else:
            tr, te = train_test_split(np.arange(len(yv)), test_size=0.2, stratify=yv, random_state=seed)
        pp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(X.iloc[tr])
        Xtr, Xte, ytr, yte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te]), yv[tr], yv[te]
        if groups is not None:
            inner = list(StratifiedGroupKFold(a.cv, shuffle=True, random_state=seed)
                         .split(Xtr, ytr, groups.iloc[tr]))
        else:
            inner = list(StratifiedKFold(a.cv, shuffle=True, random_state=seed).split(Xtr, ytr))

        for mname in a.models:
            factory, specs = SPACES[mname]
            n = len(grid_points(specs))

            def objective(p, factory=factory):
                return float(cross_val_score(factory(seed).set_params(**p), Xtr, ytr, cv=inner,
                                             scoring=a.scoring).mean())

            for method in ["default", "grid", "random", "optuna"]:
                t0 = time.time()
                if method == "default":
                    params, cv_best, evals = {}, objective({}), 1
                else:
                    ev = run_search(method, specs, objective, n, seed)
                    scores = np.array([s for _, s in ev])
                    params, cv_best, evals = ev[int(scores.argmax())][0], scores.max(), len(ev)
                    curves.setdefault((mname, method), []).append(np.maximum.accumulate(scores))
                model = factory(seed).set_params(**params).fit(Xtr, ytr)
                s, _ = R.score(model, Xte, yte, k, "macro")
                rows.append(dict(dataset=a.dataset, model=mname, method=method, seed=seed, cv_best=cv_best,
                                 evals=evals, time_s=time.time() - t0, **{f"test_{m}": v for m, v in s.items()}))
                print(f"seed {seed} {mname:16s} {method:8s} cv={cv_best:.3f} test_acc={s['accuracy']:.3f} "
                      f"test_f1(macro)={s['f1']:.3f} ({rows[-1]['time_s']:.0f}s, {evals} evals)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"{a.dataset}_tuning_raw.csv"), index=False)
    cols = ["cv_best", "test_accuracy", "test_f1", "test_auprc", "time_s"]
    d2 = df.copy()
    d2[cols[:4]] = d2[cols[:4]] * 100  # scores in %, time stays in seconds
    g = d2.groupby(["model", "method"])[cols]
    m, sd = g.mean().round(1), g.std().round(1)
    summ = m.astype(str) + " ± " + sd.astype(str)
    summ.to_csv(os.path.join(a.out, f"{a.dataset}_tuning_summary.csv"))
    print(f"\n=== {a.dataset}: mean ± std over {a.seeds} seeds (scoring = {a.scoring}; test F1 is macro) ===")
    print(summ.to_string())

    fig, axes = plt.subplots(1, len(a.models), figsize=(5 * len(a.models), 4), squeeze=False)
    for ax, mname in zip(axes[0], a.models):
        for method in ["grid", "random", "optuna"]:
            if (mname, method) in curves:
                c = np.mean(curves[(mname, method)], axis=0)
                ax.plot(range(1, len(c) + 1), c, label=method)
        ax.set_title(mname); ax.set_xlabel("evaluations"); ax.set_ylabel(f"best CV {a.scoring} so far")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{a.dataset}_tuning_convergence.png"), dpi=150)
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
