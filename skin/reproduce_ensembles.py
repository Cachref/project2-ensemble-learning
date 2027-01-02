#!/usr/bin/env python3
"""
Baseline reproduction of Mahajan et al. (2024), "A comparative evaluation of machine
learning ensemble approaches for disease prediction using multiple datasets",
Health and Technology 14:597-613, restricted to the two skin datasets (D15, D16).

Usage examples
--------------
  python reproduce_ensembles.py --dataset demo --fast                    # pipeline smoke test
  python reproduce_ensembles.py --dataset D16 --seeds 5                  # UCI Dermatology (auto-download)
  python reproduce_ensembles.py --dataset D15 --ham-path HAM10000_metadata.csv --ham-features paper_guess
  python reproduce_ensembles.py --dataset D15 --ham-path HAM10000_metadata.csv --ham-features clinical --group-split

Everything the paper does not specify is an explicit, documented choice (see README.md).
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# Optional boosting libraries
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

DERM_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.data"

# ----------------------------------------------------------------------------------------
# Published results (paper Tables 3, 5, 7, 9, 11, 13), in %, same order as PAPER_MODELS
# ----------------------------------------------------------------------------------------
PAPER_MODELS = ["classical_bagging", "decision_tree", "dagging", "random_forest", "extra_trees",
                "random_subspace", "classical_boosting", "adaboost", "catboost", "xgboost",
                "lightgbm", "logitboost", "classical_stacking", "two_level_stacking",
                "multi_level_stacking"]


def _with(base, **idx):
    v = [base] * 15
    for k, val in idx.items():
        v[PAPER_MODELS.index(k)] = val
    return v


PUBLISHED = {
    "D16": {
        "accuracy": _with(96, multi_level_stacking=97),
        "precision": _with(92),
        "recall": _with(96, multi_level_stacking=97),
        "f1": _with(94),
        "auc": _with(89),
        "auprc": [68, 73, 69, 69, 69, 72, 65, 66, 69, 66, 65, 65, 73, 73, 76],
    },
    "D15": {
        "accuracy": _with(100, logitboost=98),
        "precision": _with(100, classical_boosting=96, logitboost=98),
        "recall": _with(100, classical_boosting=96, logitboost=98),
        "f1": _with(100, classical_boosting=96, logitboost=98),
        "auc": _with(100, logitboost=97),
        "auprc": _with(100, logitboost=99),
    },
}
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]


# ----------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------
def load_derm(path=None):
    """D16: UCI Dermatology, 366 x (34 features + class); '?' = missing (Age)."""
    df = pd.read_csv(path or DERM_URL, header=None, na_values="?")
    assert df.shape[1] == 35, f"unexpected shape {df.shape}"
    return df.iloc[:, :34].copy(), df.iloc[:, 34].copy(), None


HAM_FEATURES = {
    # 6 attributes = 7 CSV columns minus the target 'dx'. Our guess at what the paper used.
    "paper_guess": ["lesion_id", "image_id", "dx_type", "age", "sex", "localization"],
    "clinical_dxtype": ["dx_type", "age", "sex", "localization"],
    "clinical": ["age", "sex", "localization"],
}


def load_ham(path, feature_set):
    """D15: HAM10000 metadata. Categorical columns are label-encoded on the WHOLE dataset
    (as the paper's 'labelling categorical features' suggests), identifiers included."""
    df = pd.read_csv(path)
    y = df["dx"].copy()
    groups = df["lesion_id"].copy()
    X = df[HAM_FEATURES[feature_set]].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            codes = pd.Categorical(X[c]).codes.astype(float)
            codes[codes < 0] = np.nan
            X[c] = codes
    return X, y, groups


def load_demo():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=400, n_features=20, n_informative=10, n_classes=6,
                               n_clusters_per_class=1, random_state=0)
    return pd.DataFrame(X), pd.Series(y), None


def explore(X, y, name, out):
    print(f"\n=== EDA: {name} ===")
    print("shape:", X.shape)
    print("missing values per column (non-zero only):\n", X.isna().sum()[X.isna().sum() > 0].to_string() or "none")
    print("class distribution:\n", y.value_counts().to_string())
    print("majority-class baseline accuracy: %.3f" % (y.value_counts(normalize=True).max()))
    ax = y.value_counts().plot(kind="bar", title=f"{name}: class distribution")
    ax.figure.tight_layout()
    ax.figure.savefig(os.path.join(out, f"{name}_class_distribution.png"), dpi=150)
    plt.close(ax.figure)


# ----------------------------------------------------------------------------------------
# Models: (estimator, param_grid). Names follow PAPER_MODELS plus extras (mlp, soft_voting).
# ----------------------------------------------------------------------------------------
def make_models(seed, cv, fast):
    n = 50 if fast else 200
    dt = lambda: DecisionTreeClassifier(random_state=seed)
    lr = lambda: LogisticRegression(max_iter=3000)
    L0 = lambda: [("rf", RandomForestClassifier(n_estimators=100, random_state=seed)),
                  ("svc", SVC(probability=True, random_state=seed)),
                  ("knn", KNeighborsClassifier())]
    L1 = lambda: [("lr", lr()), ("dt", dt())]
    L2 = lambda: [("lr", lr()), ("knn", KNeighborsClassifier())]
    st = lambda est, final: StackingClassifier(est, final_estimator=final, cv=cv, n_jobs=1)

    m = {
        # --- bagging family ---
        "classical_bagging": (BaggingClassifier(estimator=dt(), random_state=seed),
                              {"n_estimators": [n // 2, n], "max_samples": [0.7, 1.0]}),
        "decision_tree": (dt(), {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 3, 5]}),
        # Dagging approximation: disjoint-like subsets (no bootstrap, 10% each), majority vote
        "dagging": (BaggingClassifier(estimator=dt(), n_estimators=10, max_samples=0.1,
                                      bootstrap=False, random_state=seed),
                    {"n_estimators": [10, 20]}),
        "random_forest": (RandomForestClassifier(random_state=seed),
                          {"n_estimators": [n], "max_depth": [None, 10]}),
        "extra_trees": (ExtraTreesClassifier(random_state=seed),
                        {"n_estimators": [n], "max_depth": [None, 10]}),
        # Random subspace: all samples, random feature subsets
        "random_subspace": (BaggingClassifier(estimator=dt(), n_estimators=n, bootstrap=False,
                                              max_samples=1.0, random_state=seed),
                            {"max_features": [0.3, 0.5, 0.8]}),
        # --- boosting family ---
        "classical_boosting": (GradientBoostingClassifier(random_state=seed),  # our interpretation
                               {"n_estimators": [n], "learning_rate": [0.05, 0.1]}),
        "adaboost": (AdaBoostClassifier(random_state=seed),
                     {"n_estimators": [n], "learning_rate": [0.5, 1.0]}),
        # LogitBoost approximation: Newton-style additive logistic model with stumps
        "logitboost": (GradientBoostingClassifier(max_depth=1, random_state=seed),
                       {"n_estimators": [n, 2 * n], "learning_rate": [0.1, 0.3]}),
        # --- stacking family (base/meta choices are ours; the paper does not specify them) ---
        "classical_stacking": (st(L0(), lr()), {}),
        "two_level_stacking": (st(L0(), st(L1(), lr())), {}),
        "multi_level_stacking": (st(L0(), st(L1(), st(L2(), lr()))), {}),
        # --- alternatives beyond the paper ---
        "mlp": (Pipeline([("clf", MLPClassifier(max_iter=1000, early_stopping=True, random_state=seed))]),
                {"clf__hidden_layer_sizes": [(64,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}),
        "soft_voting": (VotingClassifier(L0(), voting="soft"), {}),
    }
    if CatBoostClassifier is not None:
        m["catboost"] = (CatBoostClassifier(verbose=0, random_seed=seed, thread_count=2),
                         {"iterations": [n], "depth": [4, 6]})
    if XGBClassifier is not None:
        m["xgboost"] = (XGBClassifier(random_state=seed, n_jobs=2, eval_metric="mlogloss"),
                        {"n_estimators": [n], "max_depth": [3, 6], "learning_rate": [0.1, 0.3]})
    if LGBMClassifier is not None:
        m["lightgbm"] = (LGBMClassifier(random_state=seed, verbose=-1, n_jobs=2),
                         {"n_estimators": [n], "num_leaves": [15, 31], "learning_rate": [0.1]})
    return m


# ----------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------
def score(model, Xte, yte, k, average="weighted"):
    proba = model.predict_proba(Xte)
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average=average, zero_division=0)
    if k == 2:
        auc = roc_auc_score(yte, proba[:, 1])
        auprc = average_precision_score(yte, proba[:, 1])
    else:
        auc = roc_auc_score(yte, proba, multi_class="ovr", average="macro")
        auprc = average_precision_score(label_binarize(yte, classes=range(k)), proba, average="macro")
    return dict(accuracy=accuracy_score(yte, pred), precision=p, recall=r, f1=f, auc=auc,
                auprc=auprc), pred


def run(args):
    os.makedirs(args.out, exist_ok=True)
    if args.dataset == "D16":
        X, y, groups = load_derm(args.derm_path)
    elif args.dataset == "D15":
        if not args.ham_path:
            raise SystemExit("D15 needs --ham-path HAM10000_metadata.csv")
        X, y, groups = load_ham(args.ham_path, args.ham_features)
        if not args.group_split:
            groups = None
    else:
        X, y, groups = load_demo()
    explore(X, y, args.dataset, args.out)
    le = LabelEncoder()
    yv = le.fit_transform(y)
    k = len(le.classes_)

    prep = lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    rows, preds_store = [], {}
    for seed in range(args.seeds):
        # outer split: stratified (grouped by lesion if requested) 80/20
        if groups is not None:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            tr, te = next(sgkf.split(X, yv, groups))
        else:
            tr, te = train_test_split(np.arange(len(yv)), test_size=0.2, stratify=yv, random_state=seed)
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], yv[tr], yv[te]
        pp = prep().fit(Xtr)  # scaler/imputer fitted on train only
        Xtr_s, Xte_s = pp.transform(Xtr), pp.transform(Xte)
        if groups is not None:
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                         .split(Xtr_s, ytr, groups.iloc[tr]))
        else:
            inner = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr_s, ytr))
        for name, (est, grid) in make_models(seed, inner, args.fast).items():
            t0 = time.time()
            try:
                if grid and not args.fast:
                    est = GridSearchCV(est, grid, cv=inner, scoring="accuracy", n_jobs=1)
                est.fit(Xtr_s, ytr)
                s, pred = score(est, Xte_s, yte, k, args.average)
            except Exception as e:
                print(f"  [skip] {name}: {type(e).__name__}: {e}")
                continue
            s.update(dataset=args.dataset, model=name, seed=seed, fit_s=time.time() - t0)
            rows.append(s)
            preds_store[(name, seed)] = (yte, pred)
            print(f"seed {seed} {name:22s} acc={s['accuracy']:.3f} f1={s['f1']:.3f} "
                  f"auc={s['auc']:.3f} auprc={s['auprc']:.3f} ({s['fit_s']:.1f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, f"{args.dataset}_raw_results.csv"), index=False)
    summ = res.groupby("model")[METRICS + ["fit_s"]].agg(["mean", "std"])
    summ.to_csv(os.path.join(args.out, f"{args.dataset}_summary.csv"))
    print("\n=== Mean over seeds ===")
    print((res.groupby("model")[METRICS].mean() * 100).round(1).to_string())

    compare(res, args)
    confusion(res, preds_store, le, args)
    return res


def compare(res, args):
    if args.dataset not in PUBLISHED:
        return
    pub = pd.DataFrame(PUBLISHED[args.dataset], index=PAPER_MODELS)
    rep = res.groupby("model")[METRICS].mean().mul(100).reindex(PAPER_MODELS)
    delta = rep - pub
    out = pd.concat({"reproduced": rep, "published": pub, "delta": delta}, axis=1).round(1)
    out.to_csv(os.path.join(args.out, f"{args.dataset}_repro_vs_published.csv"))
    print("\n=== Reproduced - published (percentage points) ===")
    print(delta.round(1).to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(delta.values.astype(float), cmap="RdBu", vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(range(len(METRICS)), METRICS)
    ax.set_yticks(range(len(delta)), delta.index)
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="reproduced - published (pp)")
    ax.set_title(f"{args.dataset}: reproduced vs published")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"{args.dataset}_delta_heatmap.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(PAPER_MODELS))
    ax.bar(x - 0.2, rep["f1"], 0.4, label="reproduced (mean)")
    ax.bar(x + 0.2, pub["f1"], 0.4, label="published")
    sd = res.groupby("model")["f1"].std().mul(100).reindex(PAPER_MODELS)
    ax.errorbar(x - 0.2, rep["f1"], yerr=sd, fmt="none", ecolor="k", capsize=2)
    ax.set_xticks(x, PAPER_MODELS, rotation=60, ha="right")
    ax.set_ylabel("F1 (%)")
    ax.legend()
    ax.set_title(f"{args.dataset}: F1, reproduced vs published")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"{args.dataset}_f1_comparison.png"), dpi=150)
    plt.close(fig)


def confusion(res, preds_store, le, args):
    best = res.groupby("model")["f1"].mean().idxmax()
    yt, yp = preds_store[(best, 0)]
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(confusion_matrix(yt, yp), display_labels=le.classes_).plot(ax=ax, colorbar=False)
    ax.set_title(f"{args.dataset}: {best} (seed 0)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"{args.dataset}_confusion_{best}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["D15", "D16", "demo"], default="D16")
    ap.add_argument("--derm-path", help="local dermatology.data (otherwise downloaded from UCI)")
    ap.add_argument("--ham-path", help="HAM10000_metadata.csv")
    ap.add_argument("--ham-features", choices=list(HAM_FEATURES), default="paper_guess")
    ap.add_argument("--group-split", action="store_true", help="split HAM10000 by lesion_id")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--average", default="weighted", choices=["weighted", "macro"],
                    help="averaging for precision/recall/F1 (paper does not say)")
    ap.add_argument("--fast", action="store_true", help="no grid search, fewer trees")
    ap.add_argument("--out", default="results")
    run(ap.parse_args())
