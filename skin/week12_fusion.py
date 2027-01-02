#!/usr/bin/env python3
"""
Week 12, research contribution: does adding clinical metadata to a CNN help on HAM10000?

Idea (stacking, as in the paper, but across modalities): the CNN's class probabilities on the
VALIDATION images become input features of a small second-level model, together with age, sex and
body location. The second-level model is trained on the validation rows only and scored on the
lesion-grouped TEST rows, which neither the CNN nor the second level has seen.

Models compared (same test rows, same metrics):
  cnn_only            the CNN as is
  cnn_recalibrated    logistic regression on the CNN probabilities only (control: effect of refitting alone)
  clinical_only       logistic regression on the metadata only, same validation rows (control)
  fusion_lr           logistic regression on CNN probabilities + metadata
  fusion_lgbm         small LightGBM on CNN probabilities + metadata

Needs the folder written by week12_cnn.py (cnn_test_proba_seed*.npz with validation probabilities).
Usage:
  python week12_fusion.py --cnn-dir cnn_balanced --out fusion_balanced

Caveat: the CNN was early-stopped on the same validation images, so its validation probabilities are
slightly optimistic; the second level may trust the CNN a little too much. Only ~1000 rows train the
second level, so rare classes are learned from a handful of examples.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from week12_cnn import metrics

COLS = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro", "auc", "auprc"]


def clinical_matrix(meta):
    parts = [pd.DataFrame({"age": meta["age"]}), pd.get_dummies(meta["sex"], prefix="sex"),
             pd.get_dummies(meta["localization"], prefix="loc")]
    return pd.concat(parts, axis=1).astype(float).to_numpy()


def full_proba(model, X, k):
    """predict_proba padded to k columns (a class may be absent from the small training set)."""
    out = np.full((len(X), k), 1e-6)
    out[:, model.classes_] = model.predict_proba(X)
    return out / out.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-dir", required=True)
    ap.add_argument("--ham-path", default="HAM10000_metadata.csv")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                    help="class weighting for the second-level logistic regression")
    ap.add_argument("--out", default="week12_fusion")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(a.ham_path)
    le = LabelEncoder()
    y = le.fit_transform(meta["dx"])
    k = len(le.classes_)
    Xc = clinical_matrix(meta)
    cw = None if a.class_weight == "none" else "balanced"
    files = sorted(glob.glob(os.path.join(a.cnn_dir, "cnn_test_proba_seed*.npz")))
    if not files:
        raise SystemExit(f"No cnn_test_proba_seed*.npz in {a.cnn_dir}")
    logit = lambda p: np.log(np.clip(p, 1e-4, 1.0))

    rows = []
    for f in files:
        seed = int(re.search(r"seed(\d+)", f).group(1))
        d = np.load(f, allow_pickle=True)
        if "val_proba" not in d.files:
            raise SystemExit(f"{f} has no validation probabilities: re-run week12_cnn.py (new version).")
        assert list(d["classes"]) == list(le.classes_), "class order differs from the metadata"
        va, te, pv, pt = d["val_idx"], d["test_idx"], d["val_proba"], d["proba"]

        imp = SimpleImputer(strategy="median").fit(Xc[va])
        sc = StandardScaler().fit(imp.transform(Xc[va]))
        C_va, C_te = sc.transform(imp.transform(Xc[va])), sc.transform(imp.transform(Xc[te]))
        L_va, L_te = logit(pv), logit(pt)
        both_va, both_te = np.hstack([L_va, C_va]), np.hstack([L_te, C_te])
        raw_va, raw_te = np.hstack([pv, C_va]), np.hstack([pt, C_te])

        def lr():
            return LogisticRegression(max_iter=3000, C=1.0, class_weight=cw)

        results = {"cnn_only": pt}
        for name, (Xa, Xb) in {"cnn_recalibrated": (L_va, L_te), "clinical_only": (C_va, C_te),
                               "fusion_lr": (both_va, both_te)}.items():
            results[name] = full_proba(lr().fit(Xa, y[va]), Xb, k)
        gb = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=10,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                            verbose=-1, n_jobs=2, class_weight=cw).fit(raw_va, y[va])
        results["fusion_lgbm"] = full_proba(gb, raw_te, k)

        for name, proba in results.items():
            m = metrics(y[te], proba, k)
            rows.append(dict(model=name, seed=seed, **m))
            print(f"seed {seed} {name:17s} acc={m['accuracy']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
                  f"f1_macro={m['f1_macro']:.3f} auc={m['auc']:.3f} auprc={m['auprc']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "fusion_raw.csv"), index=False)
    d2 = df.copy()
    d2[COLS] = d2[COLS] * 100
    g = d2.groupby("model")[COLS]
    summ = g.mean().round(1).astype(str)
    if len(files) > 1:
        summ = summ + " ± " + g.std().round(1).astype(str)
    order = ["cnn_only", "cnn_recalibrated", "clinical_only", "fusion_lr", "fusion_lgbm"]
    summ = summ.loc[order]
    summ.to_csv(os.path.join(a.out, "fusion_summary.csv"))
    print(f"\n=== mean ± std over {len(files)} seeds, lesion-grouped test split (%) ===")
    print(summ.to_string())

    piv = d2.pivot(index="seed", columns="model", values="balanced_accuracy")
    print("\nPer-seed balanced accuracy difference, fusion minus cnn_only (pp):")
    for m in ["fusion_lr", "fusion_lgbm"]:
        diff = (piv[m] - piv["cnn_only"]).round(1)
        print(f"  {m:12s} {diff.tolist()}  (better in {(diff > 0).sum()} of {len(diff)} seeds)")
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
