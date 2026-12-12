# -*- coding: utf-8 -*-
"""Step 16 — Degradation-seed robustness of the controlled LFW experiment (Reviewer 2, comment 6).
Reads the per-probe rank files of the three degradation realizations and returns paired Rank-1 differences with
identity-clustered bootstrap intervals, per realization and pooled over realizations."""
from pathlib import Path
import numpy as np, pandas as pd

RC = Path(__file__).resolve().parent
DIRS = {0: RC / "results_synth2" / "per_probe", 1: RC / "results_synth2_d1" / "per_probe", 2: RC / "results_synth2_d2" / "per_probe"}
SIZES = [8, 12, 16, 24, 32]; RECS = ["arcface", "adaface"]; RESTS = ["gfpgan_v1.4_w0.5", "codeformer_w0.5", "realesrgan"]


def boot(d, ident, n_boot, rng):
    idx = pd.Series(np.arange(len(ident))).groupby(ident).indices
    groups = list(idx.values()); n = len(groups)
    sums = np.array([d[g].sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    draws = rng.integers(0, n, size=(n_boot, n))
    b = sums[draws].sum(1) / cnts[draws].sum(1) * 100
    lo, hi = np.percentile(b, [2.5, 97.5])
    return d.mean() * 100, lo, hi


def load(k, n, rec, c):
    ti = "unrestored" if c == "none" else "restored"
    f = DIRS[k] / f"synth_{n}px_{rec}_{c}_seed{k}_{ti}.csv"
    if not f.exists():
        return None
    return pd.read_csv(f, usecols=["probe_id", "rank_of_true"], dtype={"probe_id": str}).set_index("probe_id")["rank_of_true"]


def compute(n_boot=2000, seed=0):
    rows = []
    for n in SIZES:
        for rec in RECS:
            base = {k: load(k, n, rec, "none") for k in DIRS}
            for c in RESTS:
                per = {}
                for k in DIRS:
                    r = load(k, n, rec, c)
                    if r is None or base[k] is None:
                        continue
                    ids = base[k].index
                    assert list(ids) == list(r.index) or set(ids) == set(r.index)
                    r = r.loc[ids]
                    d = (r.values <= 1).astype(float) - (base[k].values <= 1).astype(float)
                    ident = np.array([i.split("__")[0] for i in ids])
                    rng = np.random.default_rng([seed, n, RECS.index(rec), RESTS.index(c), k])   # independent of the other rows
                    m, lo, hi = boot(d, ident, n_boot, rng)
                    rows.append(dict(size=n, rec=rec, restorer=c, real=str(k), base=(base[k].values <= 1).mean() * 100, rest=(r.values <= 1).mean() * 100, delta=m, lo=lo, hi=hi))
                    per[k] = (pd.Series(d, index=ids), ident)
                if len(per) >= 2:
                    ids = per[min(per)][0].index
                    d = np.mean([per[k][0].loc[ids].values for k in per], 0)
                    rng = np.random.default_rng([seed, n, RECS.index(rec), RESTS.index(c), 99])
                    m, lo, hi = boot(d, per[min(per)][1], n_boot, rng)
                    rows.append(dict(size=n, rec=rec, restorer=c, real="pooled", base=np.nan, rest=np.nan, delta=m, lo=lo, hi=hi, n_real=len(per)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    df = compute()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.round(2).to_string(index=False))
    if len(sys.argv) > 1:
        df.to_csv(sys.argv[1], index=False)
