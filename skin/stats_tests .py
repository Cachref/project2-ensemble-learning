#!/usr/bin/env python3
"""
Week 12, step 1: are the differences between models real, or just seed-to-seed noise?

Reads a *_raw_results.csv produced by reproduce_ensembles.py (one row per model x seed) and runs:
  1. Friedman test over all models (seeds are the blocks) + average ranks.
  2. Every model vs the best-ranked model: paired Wilcoxon, Holm-corrected, and the
     Nadeau-Bengio corrected resampled t-test (accounts for overlapping training sets).
  3. The paper's central claim: best stacking variant vs best non-stacking variant.

Usage:
  python stats_tests.py results/D16_raw_results.csv --metric f1
  python stats_tests.py results_d16_10seeds/D16_raw_results.csv --metric accuracy --out stats_d16

Caveat: with n seeds, the smallest possible two-sided exact Wilcoxon p-value is 2/2^n.
With 5 seeds that is 0.0625, so NOTHING can be significant at 0.05. Use >= 8 seeds.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

STACKING = ["classical_stacking", "two_level_stacking", "multi_level_stacking"]
ALTERNATIVES = ["mlp", "soft_voting"]


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def wilcoxon_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def corrected_t_p(a, b, test_frac):
    """Nadeau & Bengio (2003) corrected resampled t-test, two-sided."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    if k < 2 or np.allclose(d, 0):
        return 1.0
    var = d.var(ddof=1) * (1.0 / k + test_frac / (1.0 - test_frac))
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt(var)
    return float(2 * stats.t.sf(abs(t), k - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_csv")
    ap.add_argument("--metric", default="f1",
                    choices=["accuracy", "precision", "recall", "f1", "auc", "auprc",
                             "balanced_accuracy", "f1_macro", "f1_weighted"])
    ap.add_argument("--test-frac", type=float, default=0.2, help="fraction of data in the test split")
    ap.add_argument("--exclude", nargs="*", default=ALTERNATIVES,
                    help="models left out of the paper comparison (default: mlp soft_voting)")
    ap.add_argument("--out", default=None, help="output prefix (default: next to the CSV)")
    a = ap.parse_args()

    raw = pd.read_csv(a.raw_csv)
    piv = raw.pivot(index="seed", columns="model", values=a.metric).dropna(axis=1) * 100
    piv = piv[[c for c in piv.columns if c not in a.exclude]]
    n = len(piv)
    prefix = a.out or os.path.splitext(a.raw_csv)[0].replace("_raw_results", "") + f"_stats_{a.metric}"
    print(f"{a.raw_csv}: {n} seeds x {piv.shape[1]} models, metric = {a.metric} (in %)")
    print(f"Smallest possible exact Wilcoxon p with {n} seeds: {2 / 2 ** n:.4f}"
          + ("   <-- cannot reach 0.05, use more seeds" if 2 / 2 ** n > 0.05 else ""))

    # 1. Friedman + ranks
    fr = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False).mean()
    print(f"\nFriedman test: chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4g}")

    # 2. each model vs the best-ranked model
    best = ranks.idxmin()
    rows = []
    for m in piv.columns:
        d = piv[m] - piv[best]
        ci = stats.t.ppf(0.975, n - 1) * piv[m].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append(dict(model=m, mean=piv[m].mean(), std=piv[m].std(ddof=1), ci95=ci,
                         avg_rank=ranks[m], diff_vs_best=d.mean(),
                         p_wilcoxon=np.nan if m == best else wilcoxon_p(piv[m], piv[best]),
                         p_corrected_t=np.nan if m == best else corrected_t_p(piv[m], piv[best], a.test_frac)))
    t = pd.DataFrame(rows).set_index("model").sort_values("avg_rank")
    others = t.index != best
    t.loc[others, "p_wilcoxon_holm"] = holm(t.loc[others, "p_wilcoxon"].values)
    t.loc[others, "p_corrected_t_holm"] = holm(t.loc[others, "p_corrected_t"].values)
    print(f"\nBest-ranked model: {best}")
    print(t.round(3).to_string())
    t.round(4).to_csv(prefix + ".csv")

    # 3. the paper's claim: stacking > everything else
    stk = [m for m in STACKING if m in piv.columns]
    non = [m for m in piv.columns if m not in STACKING]
    if stk and non:
        bs, bn = piv[stk].mean().idxmax(), piv[non].mean().idxmax()
        d = piv[bs] - piv[bn]
        print(f"\nPaper's claim, best stacking ({bs}) vs best non-stacking ({bn}):")
        print(f"  mean difference = {d.mean():+.2f} pp (stacking minus non-stacking)")
        print(f"  Wilcoxon p = {wilcoxon_p(piv[bs], piv[bn]):.4f}, corrected t-test p = "
              f"{corrected_t_p(piv[bs], piv[bn], a.test_frac):.4f}")
        print("  (note: two tests on one comparison; with other families tested too, "
              "the evidence is weaker than either p-value alone suggests)")

    # plot: mean with 95% CI, sorted
    s = t.sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s.index, s["mean"], xerr=s["ci95"], color=["tab:red" if m in STACKING else "tab:blue" for m in s.index],
            capsize=3)
    ax.set_xlim(max(0, s["mean"].min() - 5), min(100, s["mean"].max() + 3))
    ax.set_xlabel(f"{a.metric} (%), mean and 95% CI over {n} seeds   (red = stacking)")
    fig.tight_layout()
    fig.savefig(prefix + ".png", dpi=150)
    print(f"\nSaved {prefix}.csv and {prefix}.png")


if __name__ == "__main__":
    main()
