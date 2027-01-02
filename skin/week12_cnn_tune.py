#!/usr/bin/env python3
"""
Week 12: optimise the CNN (Bayesian search with Optuna) and compare it fairly with the other models.

Protocol, per seed (same lesion-grouped splits as week12_cnn.py, so results are directly comparable):
  1. Tuning uses ONLY the training and validation images. The test images are never touched.
     Objective = mean of validation macro-F1 and validation balanced accuracy (decided in advance,
     because HAM10000 is imbalanced and accuracy rewards predicting the majority class).
  2. The default configuration is enqueued as the first trial, so tuning cannot do worse than the
     default on validation; poor trials are pruned early.
  3. The best configuration and the default configuration are both retrained with the same final
     budget, then scored once on the test images.
  4. Optional (--tune-lgbm): LightGBM on the raw pixels gets the SAME number of tuning trials, so the
     comparison "tuned ANN vs tuned tree model" is fair.

Usage (project folder, .venv python, hmnist_28_28_RGB.csv next to this file):
  python week12_cnn_tune.py --seeds 1 --trials 2 --trial-epochs 2 --final-epochs 2 --out tune_smoke   # smoke test
  python week12_cnn_tune.py --seeds 3 --trials 12 --out cnn_tuned                                     # real run
  python week12_cnn_tune.py --seeds 3 --trials 12 --tune-lgbm --out cnn_tuned                         # + tuned LightGBM
  python week12_cnn_tune.py --seeds 10 --params-json cnn_tuned/best_params_seed0.json --out cnn_tuned10
      (evaluates one fixed configuration on many seeds, for statistics; the configuration was chosen on
       seed 0's train/validation images, which may appear in other seeds' test sets: a small optimism,
       to be stated in the report)
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
import reproduce_ensembles as R
from week12_cnn import load_images, metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT = dict(lr=1e-3, weight_decay=1e-4, dropout=0.4, width=32, hidden=128, batch=128,
               cw_power=0.0, label_smoothing=0.0)  # = the configuration of week12_cnn.py (plain)


def objective_score(y, proba):
    pred = proba.argmax(1)
    f1 = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2]
    return 0.5 * (f1 + balanced_accuracy_score(y, pred))


def cnn_space(trial):
    return dict(lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
                dropout=trial.suggest_float("dropout", 0.1, 0.6),
                width=trial.suggest_categorical("width", [16, 32, 64]),
                hidden=trial.suggest_categorical("hidden", [64, 128, 256]),
                batch=trial.suggest_categorical("batch", [64, 128, 256]),
                cw_power=trial.suggest_float("cw_power", 0.0, 1.0),  # 0 = no class weights, 1 = fully balanced
                label_smoothing=trial.suggest_float("label_smoothing", 0.0, 0.1))


def predict(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(model(X[i:i + 512]), 1) for i in range(0, len(X), 512)]).numpy()


def train(imgs, y, trn, va, k, hp, seed, max_epochs, patience, report=None, verbose=False):
    """Trains a small CNN; keeps the weights of the epoch with the best validation score."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    mean = imgs[trn].mean(axis=(0, 2, 3), keepdims=True)
    std = imgs[trn].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    prep = lambda idx: torch.tensor((imgs[idx] - mean) / std, dtype=torch.float32)
    Xtr, Xva = prep(trn), prep(va)
    ytr = torch.tensor(y[trn], dtype=torch.long)
    ch, size, w = imgs.shape[1], imgs.shape[2], hp["width"]
    s = size // 8

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    model = nn.Sequential(block(ch, w), block(w, 2 * w), block(2 * w, 4 * w), nn.Flatten(),
                          nn.Dropout(hp["dropout"]), nn.Linear(4 * w * s * s, hp["hidden"]), nn.ReLU(),
                          nn.Dropout(hp["dropout"]), nn.Linear(hp["hidden"], k))
    counts = np.maximum(np.bincount(y[trn], minlength=k), 1)
    weights = torch.tensor((len(trn) / (k * counts)) ** hp["cw_power"], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=hp["label_smoothing"])
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_state, bad = -1.0, None, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            if len(idx) < 2:  # BatchNorm needs more than one sample
                continue
            xb, yb = Xtr[idx], ytr[idx]
            f = (torch.rand(len(xb)) < 0.5)[:, None, None, None]
            xb = torch.where(f, xb.flip(3), xb)
            f = (torch.rand(len(xb)) < 0.5)[:, None, None, None]
            xb = torch.where(f, xb.flip(2), xb)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sc = objective_score(y[va], predict(model, Xva))
        sched.step(sc)
        if verbose:
            print(f"    epoch {ep + 1:2d}  validation score = {sc:.3f}", flush=True)
        if report is not None:
            report(ep, sc)
        if sc > best:
            best, bad = sc, 0
            best_state = {name: v.clone() for name, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return dict(score=best, model=model, prep=prep, state=best_state)


def tune_cnn(imgs, y, trn, va, k, a, seed):
    def objective(trial):
        hp = cnn_space(trial)

        def report(ep, sc):
            trial.report(sc, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return train(imgs, y, trn, va, k, hp, seed, a.trial_epochs, 4, report=report)["score"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=4))
    study.enqueue_trial(DEFAULT)
    study.optimize(objective, n_trials=a.trials)
    return study


def tune_lgbm(Xpix, y, trn, va, te, k, a, seed):
    nj = max(1, min(4, os.cpu_count() or 1))

    def make(p):
        return LGBMClassifier(**p, random_state=seed, verbose=-1, n_jobs=nj)

    def objective(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 300),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 8, 64, log=True),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 0.5),
                 min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
        return objective_score(y[va], make(p).fit(Xpix[trn], y[trn]).predict_proba(Xpix[va]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(dict(n_estimators=150, learning_rate=0.1, num_leaves=31, colsample_bytree=0.3,
                             min_child_samples=20, reg_lambda=1e-3))
    study.optimize(objective, n_trials=a.trials)
    best = make(study.best_params).fit(Xpix[trn], y[trn])
    return best.predict_proba(Xpix[te]), study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-path", default="HAM10000_metadata.csv")
    ap.add_argument("--img-csv", default="hmnist_28_28_RGB.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=12, help="Optuna trials per seed (also for LightGBM)")
    ap.add_argument("--trial-epochs", type=int, default=15, help="max epochs inside a tuning trial")
    ap.add_argument("--final-epochs", type=int, default=40, help="max epochs for the final retraining")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--params-json", help="skip tuning: evaluate this fixed configuration")
    ap.add_argument("--tune-lgbm", action="store_true", help="also tune LightGBM on the pixels")
    ap.add_argument("--no-cnn", action="store_true", help="skip the CNN (to test the LightGBM part)")
    ap.add_argument("--out", default="cnn_tuned")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(a.ham_path)
    imgs = load_images(a.img_csv, meta)
    print(f"Images {imgs.shape} aligned with the metadata.")
    le = LabelEncoder()
    y = le.fit_transform(meta["dx"])
    k = len(le.classes_)
    groups = meta["lesion_id"]
    Xmeta, _, _ = R.load_ham(a.ham_path, "clinical")  # only used to build the same splits
    Xpix = imgs.reshape(len(imgs), -1)
    fixed = json.load(open(a.params_json)) if a.params_json else None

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
        print(f"\nseed {seed}: train {len(trn)}, validation {len(va)}, test {len(te)} images (split by lesion)")

        if not a.no_cnn:
            if fixed is None:
                t0 = time.time()
                study = tune_cnn(imgs, y, trn, va, k, a, seed)
                hp = {**DEFAULT, **study.best_params}
                study.trials_dataframe().to_csv(os.path.join(a.out, f"trials_seed{seed}.csv"), index=False)
                done = sum(t.state.name == "COMPLETE" for t in study.trials)
                print(f"  tuning: {len(study.trials)} trials ({done} completed), best validation score "
                      f"{study.best_value:.3f}, {time.time() - t0:.0f}s\n  best configuration: {hp}")
            else:
                hp = {**DEFAULT, **fixed}
            json.dump(hp, open(os.path.join(a.out, f"best_params_seed{seed}.json"), "w"), indent=2)

            for name, cfg in [("cnn_default", DEFAULT), ("cnn_tuned", hp)]:
                t0 = time.time()
                out = train(imgs, y, trn, va, k, cfg, seed, a.final_epochs, a.patience)
                proba = predict(out["model"], out["prep"](te))
                record(name, seed, metrics(y[te], proba, k), t0)
                if name == "cnn_tuned":
                    np.savez(os.path.join(a.out, f"cnn_test_proba_seed{seed}.npz"), test_idx=te, proba=proba,
                             val_idx=va, val_proba=predict(out["model"], out["prep"](va)), train_idx=trn,
                             classes=le.classes_)
                    import torch
                    torch.save(out["state"], os.path.join(a.out, f"cnn_seed{seed}.pt"))

        if a.tune_lgbm:
            nj = max(1, min(4, os.cpu_count() or 1))
            t0 = time.time()
            dflt = LGBMClassifier(n_estimators=150, colsample_bytree=0.3, random_state=seed, verbose=-1,
                                  n_jobs=nj).fit(Xpix[trn], y[trn])
            record("lightgbm_pixels_default", seed, metrics(y[te], dflt.predict_proba(Xpix[te]), k), t0)
            t0 = time.time()
            proba, study = tune_lgbm(Xpix, y, trn, va, te, k, a, seed)
            study.trials_dataframe().to_csv(os.path.join(a.out, f"lgbm_trials_seed{seed}.csv"), index=False)
            record("lightgbm_pixels_tuned", seed, metrics(y[te], proba, k), t0)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "tuning_raw.csv"), index=False)
    cols = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro", "auc", "auprc"]
    d2 = df.copy()
    d2[cols] = d2[cols] * 100
    g = d2.groupby("model")[cols + ["time_s"]]
    summ = g.mean().round(1).astype(str)
    if a.seeds > 1:
        summ = summ + " ± " + g.std().round(1).astype(str)
    summ.to_csv(os.path.join(a.out, "tuning_summary.csv"))
    print(f"\n=== mean ± std over {a.seeds} seeds, lesion-grouped test split (% ; time in s) ===")
    print(summ.to_string())
    piv = d2.pivot(index="seed", columns="model", values="balanced_accuracy")
    for left, right in [("cnn_tuned", "cnn_default"), ("cnn_tuned", "lightgbm_pixels_tuned")]:
        if {left, right} <= set(piv.columns):
            diff = (piv[left] - piv[right]).round(1)
            print(f"balanced accuracy, {left} minus {right}, per seed (pp): {diff.tolist()}  "
                  f"(better in {(diff > 0).sum()} of {len(diff)} seeds)")
    print(f"\nSaved results in {a.out}/")


if __name__ == "__main__":
    main()
