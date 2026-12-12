#!/usr/bin/env python
"""Step 5 — Statistical robustness of restoration gains.

Two independent layers of evidence:

  (a) Per-probe, same model:  restored vs unrestored inputs are evaluated on the
      SAME probes, so Rank-1 correctness is paired → McNemar exact test and a
      paired bootstrap 95% CI for ΔRank-K.  Works on a single trained model.
  (b) Across seeds:           ΔRank-K per seed → paired t-test and Wilcoxon
      signed-rank; mean ± std and 95% CI over seeds.

Multiple comparisons across scenarios are Holm-corrected.

    python 05_stats_tests.py --results results/results.csv --per-probe results/per_probe \
        --ranks 1 20 50 --out results/stats
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def mcnemar_rank_k(rank_u: np.ndarray, rank_r: np.ndarray, k: int):
    hu, hr = rank_u <= k, rank_r <= k
    b = int(np.sum(hu & ~hr))   # correct → incorrect after restoration
    c = int(np.sum(~hu & hr))   # incorrect → correct after restoration
    res = mcnemar([[int(np.sum(hu & hr)), b], [c, int(np.sum(~hu & ~hr))]], exact=(b + c) < 25)
    return b, c, float(res.pvalue)


def paired_bootstrap(rank_u, rank_r, k, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    hu, hr = (rank_u <= k).astype(float), (rank_r <= k).astype(float)
    n = len(hu)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = 100 * (hr[idx].mean(1) - hu[idx].mean(1))
    return 100 * (hr.mean() - hu.mean()), np.percentile(deltas, [2.5, 97.5])


def per_probe_layer(per_probe_dir: Path, scenarios, seeds, ranks, n_boot):
    rows = []
    for sc in scenarios:
        for sd in seeds:
            fu = per_probe_dir / f"{sc}_seed{sd}_unrestored.csv"
            fr = per_probe_dir / f"{sc}_seed{sd}_restored.csv"
            if not (fu.exists() and fr.exists()):
                continue
            u = pd.read_csv(fu).set_index("probe_id"); r = pd.read_csv(fr).set_index("probe_id")
            common = u.index.intersection(r.index)
            assert len(common) == len(u) == len(r), f"{sc} seed{sd}: probe sets differ"
            ru, rr = u.loc[common, "rank_of_true"].values, r.loc[common, "rank_of_true"].values
            for k in ranks:
                b, c, p = mcnemar_rank_k(ru, rr, k)
                d, (lo, hi) = paired_bootstrap(ru, rr, k, n_boot, seed=sd)
                rows.append(dict(scenario=sc, seed=sd, rank=k, n_probe=len(common), delta_pp=d, ci_lo=lo, ci_hi=hi,
                                 flips_correct_to_wrong=b, flips_wrong_to_correct=c, mcnemar_p=p))
    df = pd.DataFrame(rows)
    if len(df):
        df["mcnemar_p_holm"] = np.nan
        for k in ranks:
            m = df["rank"] == k
            df.loc[m, "mcnemar_p_holm"] = multipletests(df.loc[m, "mcnemar_p"], method="holm")[1]
    return df


def seed_layer(results: pd.DataFrame, ranks):
    rows = []
    key = ["scenario", "restorer", "train_input"]
    for keys, g in results.groupby(key):
        u = g[g.test_input == "unrestored"].set_index("seed"); r = g[g.test_input == "restored"].set_index("seed")
        seeds = sorted(set(u.index) & set(r.index))
        if len(seeds) < 2:
            continue
        for k in ranks:
            col = f"rank{k}"
            du = r.loc[seeds, col].values - u.loc[seeds, col].values
            t_p = stats.ttest_rel(r.loc[seeds, col], u.loc[seeds, col]).pvalue
            try:
                w_p = stats.wilcoxon(du).pvalue
            except ValueError:
                w_p = np.nan
            ci = stats.t.interval(0.95, len(du) - 1, loc=du.mean(), scale=stats.sem(du)) if len(du) > 1 else (np.nan, np.nan)
            rows.append(dict(scenario=keys[0], restorer=keys[1], train_input=keys[2], rank=k, n_seeds=len(seeds),
                             unrestored_mean=u.loc[seeds, col].mean(), unrestored_std=u.loc[seeds, col].std(ddof=1),
                             restored_mean=r.loc[seeds, col].mean(), restored_std=r.loc[seeds, col].std(ddof=1),
                             delta_mean=du.mean(), delta_std=du.std(ddof=1), ci_lo=ci[0], ci_hi=ci[1],
                             ttest_p=t_p, wilcoxon_p=w_p,
                             stable=bool(ci[0] > 0 or ci[1] < 0) if not np.isnan(ci[0]) else False))
    df = pd.DataFrame(rows)
    if len(df):
        for k in ranks:
            m = df["rank"] == k
            df.loc[m, "ttest_p_holm"] = multipletests(df.loc[m, "ttest_p"], method="holm")[1]
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--per-probe", default="results/per_probe")
    ap.add_argument("--ranks", type=int, nargs="*", default=[1, 20, 50])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/stats")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    res = pd.read_csv(args.results)
    scenarios, seeds = sorted(res.scenario.unique()), sorted(res.seed.unique())
    pp = per_probe_layer(Path(args.per_probe), scenarios, seeds, args.ranks, args.n_boot)
    pp.to_csv(out / "per_probe_mcnemar_bootstrap.csv", index=False)
    sl = seed_layer(res, args.ranks)
    sl.to_csv(out / "across_seeds.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== Per-probe paired tests (McNemar, bootstrap CI) ===")
    print(pp.round(4).to_string(index=False) if len(pp) else "no paired per-probe files found")
    print("\n=== Across-seed tests ===")
    print(sl.round(3).to_string(index=False) if len(sl) else "need >=2 seeds per scenario")


if __name__ == "__main__":
    main()
