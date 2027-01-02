#!/usr/bin/env python3
"""
Week 12: does an ANN beat the other models on HAM10000?  (small CNN on the 28x28 images)

Every model is evaluated on the SAME lesion-grouped splits (images of one lesion never appear in both
train and test), with the same metrics:
  cnn                  small convolutional network on the images (needs PyTorch)
  lightgbm_pixels      gradient boosting on the raw pixels (the fair tree-based competitor)
  extra_trees_pixels   Extra Trees (bagging family) on the raw pixels
  lightgbm_clinical    gradient boosting on age/sex/localisation
  random_forest_clinical
  majority             always predicts the most common class

Usage (project folder, .venv python; hmnist_28_28_RGB.csv must be extracted next to this file):
  python week12_cnn.py --no-cnn --seeds 1                 # baselines only, no PyTorch needed
  python week12_cnn.py --epochs 2 --seeds 1 --out cnn_smoke   # quick smoke test of the CNN
  python week12_cnn.py --seeds 3 --epochs 30                  # real run
"""
import argparse, os, time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from lightgbm import LGBMClassifier
import reproduce_ensembles as R

SHAPES = {2352: (28, 28, 3), 784: (28, 28, 1), 192: (8, 8, 3), 64: (8, 8, 1)}


def load_images(path, meta):
    """Returns float32 array (N, C, H, W) in [0, 1]. Aborts if rows do not line up with the metadata."""
    df = pd.read_csv(path)
    labels = df["label"].to_numpy()
    pix = df.drop(columns="label").to_numpy(dtype=np.float32) / 255.0
    if pix.shape[1] not in SHAPES:
        raise SystemExit(f"Unexpected number of pixel columns: {pix.shape[1]}")
    if len(df) != len(meta):
        raise SystemExit(f"{path} has {len(df)} rows but the metadata has {len(meta)}")
    # Alignment check: if rows match the metadata order, each label code maps to exactly one diagnosis.
    ct = pd.crosstab(labels, meta["dx"].to_numpy())
    if ((ct > 0).sum(axis=1) != 1).any() or ((ct > 0).sum(axis=0) != 1).any():
        raise SystemExit("The image rows do NOT line up with HAM10000_metadata.csv (label codes map to "
                         "several diagnoses). Stopping: results would be meaningless.")
    h, w, c = SHAPES[pix.shape[1]]
    return pix.reshape(-1, h, w, c).transpose(0, 3, 1, 2).copy()


def metrics(y, proba, k):
    pred = proba.argmax(1)
    pw = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    pm = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                f1_weighted=pw[2], f1_macro=pm[2],
                auc=roc_auc_score(y, proba, multi_class="ovr", average="macro"),
                auprc=average_precision_score(label_binarize(y, classes=range(k)), proba, average="macro"))


def run_cnn(imgs, y, trn, va, te, k, a, seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    mean = imgs[trn].mean(axis=(0, 2, 3), keepdims=True)
    std = imgs[trn].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    prep = lambda idx: torch.tensor((imgs[idx] - mean) / std, dtype=torch.float32)
    Xtr, Xva, Xte = prep(trn), prep(va), prep(te)
    ytr = torch.tensor(y[trn], dtype=torch.long)
    ch, size = imgs.shape[1], imgs.shape[2]
    s = size // 8

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    model = nn.Sequential(block(ch, 32), block(32, 64), block(64, 128), nn.Flatten(), nn.Dropout(0.4),
                          nn.Linear(128 * s * s, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, k))
    w = None
    if a.class_weight == "balanced":
        counts = np.maximum(np.bincount(y[trn], minlength=k), 1)
        w = torch.tensor(len(trn) / (k * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)

    def predict(X):
        model.eval()
        with torch.no_grad():
            return torch.cat([torch.softmax(model(X[i:i + 512]), 1) for i in range(0, len(X), 512)]).numpy()

    best, best_state, bad = -1.0, None, 0
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            xb, yb = Xtr[idx], ytr[idx]
            if a.augment:  # random flips
                f = (torch.rand(len(xb)) < 0.5)[:, None, None, None]
                xb = torch.where(f, xb.flip(3), xb)
                f = (torch.rand(len(xb)) < 0.5)[:, None, None, None]
                xb = torch.where(f, xb.flip(2), xb)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        f1 = precision_recall_fscore_support(y[va], predict(Xva).argmax(1), average="macro",
                                             zero_division=0)[2]
        print(f"    epoch {ep + 1:2d}  validation macro-F1 = {f1:.3f}", flush=True)
        if f1 > best:
            best, bad = f1, 0
            best_state = {name: v.clone() for name, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    return predict(Xte), predict(Xva), best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-path", default="HAM10000_metadata.csv")
    ap.add_argument("--img-csv", default="hmnist_28_28_RGB.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    ap.add_argument("--no-cnn", action="store_true", help="skip the CNN (baselines only)")
    ap.add_argument("--no-pixel-baseline", action="store_true")
    ap.add_argument("--out", default="week12_cnn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(a.ham_path)
    imgs = load_images(a.img_csv, meta)
    print(f"Images {imgs.shape} aligned with the metadata ({len(meta)} rows).")
    le = LabelEncoder()
    y = le.fit_transform(meta["dx"])
    k = len(le.classes_)
    groups = meta["lesion_id"]
    Xmeta, _, _ = R.load_ham(a.ham_path, "clinical")
    Xpix = imgs.reshape(len(imgs), -1)

    rows = []

    def record(name, seed, m, t0):
        rows.append(dict(model=name, seed=seed, time_s=time.time() - t0, **m))
        print(f"seed {seed} {name:24s} acc={m['accuracy']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
              f"f1_macro={m['f1_macro']:.3f} auc={m['auc']:.3f} auprc={m['auprc']:.3f}", flush=True)

    for seed in range(a.seeds):
        tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xmeta, y, groups))
        sub_tr, sub_va = next(StratifiedGroupKFold(8, shuffle=True, random_state=seed)
                              .split(np.zeros(len(tr)), y[tr], groups.iloc[tr]))
        trn, va = tr[sub_tr], tr[sub_va]
        print(f"\nseed {seed}: train {len(trn)}, validation {len(va)}, test {len(te)} images "
              f"(split by lesion)")

        # metadata baselines (trained on train+validation, preprocessing fitted on train only)
        imp, sc = SimpleImputer(strategy="median").fit(Xmeta.iloc[tr]), None
        Xm_tr = imp.transform(Xmeta.iloc[tr]); sc = StandardScaler().fit(Xm_tr)
        Xm_tr, Xm_te = sc.transform(Xm_tr), sc.transform(imp.transform(Xmeta.iloc[te]))
        base = {"majority": DummyClassifier(strategy="prior"),
                "random_forest_clinical": RandomForestClassifier(200, random_state=seed, n_jobs=2),
                "lightgbm_clinical": LGBMClassifier(random_state=seed, verbose=-1, n_jobs=2)}
        for name, mdl in base.items():
            t0 = time.time()
            mdl.fit(Xm_tr, y[tr])
            record(name, seed, metrics(y[te], mdl.predict_proba(Xm_te), k), t0)
        if not a.no_pixel_baseline:
            t0 = time.time()
            mdl = LGBMClassifier(n_estimators=150, colsample_bytree=0.3, random_state=seed, verbose=-1,
                                 n_jobs=2).fit(Xpix[tr], y[tr])
            record("lightgbm_pixels", seed, metrics(y[te], mdl.predict_proba(Xpix[te]), k), t0)
        if not a.no_pixel_baseline:
            t0 = time.time()
            mdl = ExtraTreesClassifier(300, max_features=0.1, random_state=seed, n_jobs=2).fit(Xpix[tr], y[tr])
            record("extra_trees_pixels", seed, metrics(y[te], mdl.predict_proba(Xpix[te]), k), t0)
        if not a.no_cnn:
            t0 = time.time()
            proba, proba_va, state = run_cnn(imgs, y, trn, va, te, k, a, seed)
            record("cnn", seed, metrics(y[te], proba, k), t0)
            np.savez(os.path.join(a.out, f"cnn_test_proba_seed{seed}.npz"), test_idx=te, proba=proba,
                     val_idx=va, val_proba=proba_va, train_idx=trn, classes=le.classes_)
            import torch
            torch.save(state, os.path.join(a.out, f"cnn_seed{seed}.pt"))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "cnn_vs_baselines_raw.csv"), index=False)
    cols = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro", "auc", "auprc"]
    d2 = df.copy()
    d2[cols] = d2[cols] * 100
    g = d2.groupby("model")[cols + ["time_s"]]
    summ = g.mean().round(1).astype(str)
    if a.seeds > 1:
        summ = summ + " ± " + g.std().round(1).astype(str)
    summ.to_csv(os.path.join(a.out, "cnn_vs_baselines_summary.csv"))
    print(f"\n=== mean ± std over {a.seeds} seeds, lesion-grouped test split (% ; time in s) ===")
    print(summ.to_string())
    print(f"\nMajority-class accuracy is {y.tolist().count(np.bincount(y).argmax()) / len(y):.3f}. "
          f"Saved results in {a.out}/")


if __name__ == "__main__":
    main()
