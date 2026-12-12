#!/usr/bin/env python
"""Step 14 — Identity-clustered paired statistics (revision round 1).

Per-probe Rank-K correctness is paired within a fixed checkpoint (same probe, restored vs unrestored input).
Probes of the same identity are dependent, so the bootstrap resamples IDENTITIES (clusters) with replacement
and carries all probes of a drawn identity into the replicate.  Three inference populations are reported:

  seed        : one row per (scenario, restorer, seed) — uncertainty over unseen images/identities for THIS checkpoint
  seed_pooled : per-probe differences averaged over the five seeds first, then identity-clustered — joint
                probe/identity uncertainty conditional on the trained set of checkpoints
  (seed-level uncertainty — unseen training runs — is the paired t-test across seeds in 05_stats_tests.py)

Duplicates: --duplicates <csv> (probe_id column) repeats every analysis without the byte-identical probes.

    python 14_clustered_stats.py --per-probe results/per_probe --out results/stats/clustered_raw.csv \
        --duplicates results/duplicates.csv --ranks 1 20 50
    python 14_clustered_stats.py --per-probe results_synth2/per_probe --synth --out results_synth2/stats/clustered.csv
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_boot(delta_per_probe: np.ndarray, ident: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    """delta_per_probe: per-probe paired difference (restored − unrestored correctness, in {−1,0,1} or mean over seeds).
    Returns mean (pp) and clustered 95 % percentile CI (pp)."""
    s = pd.Series(np.arange(len(ident))).groupby(ident).indices
    groups = list(s.values()); n = len(groups)
    # sum and count per cluster → fast resampling
    sums = np.array([delta_per_probe[g].sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    draws = rng.integers(0, n, size=(n_boot, n))
    boot = sums[draws].sum(1) / cnts[draws].sum(1) * 100
    return delta_per_probe.mean() * 100, *np.percentile(boot, [2.5, 97.5])


def load_pairs(per_probe: Path, synth: bool):
    """Return dict key=(scenario_base, restorer, seed) → (unrestored df, restored df)."""
    files = sorted(per_probe.glob("*.csv")); pairs = {}
    if synth:
        # synth_<N>px_<rec>_<restorer>_seed0_<restored|unrestored>.csv
        rx = re.compile(r"synth_(\d+)px_(arcface|adaface)_(.+)_seed(\d+)_(restored|unrestored)\.csv")
        base = {}
        for f in files:
            m = rx.match(f.name)
            if not m: continue
            px, rec, rest, seed, cond = m.groups()
            if cond == "unrestored": base[(px, rec, seed)] = f
        for f in files:
            m = rx.match(f.name)
            if not m or m.group(5) != "restored": continue
            px, rec, rest, seed, _ = m.groups()
            pairs[(f"synth_{px}px_{rec}", rest, int(seed))] = (base[(px, rec, seed)], f)
    else:
        rx = re.compile(r"(.+)_seed(\d+)_(restored|unrestored)\.csv")
        for f in files:
            m = rx.match(f.name)
            if not m or m.group(3) != "restored": continue
            tag, seed = m.group(1), int(m.group(2))
            u = per_probe / f"{tag}_seed{seed}_unrestored.csv"
            if not u.exists():
                # S0_adaface_gfpgan… → baseline S0_adaface_seed0_unrestored
                base_tag = re.sub(r"_(gfpgan_v1\.4_w0\.5|codeformer_w0\.5|realesrgan)$", "", tag)
                u = per_probe / f"{base_tag}_seed{seed}_unrestored.csv"
            if not u.exists(): continue
            mm = re.match(r"(.+?)_(gfpgan_v1\.4_w0\.5|codeformer_w0\.5|realesrgan)$", tag)
            scen, rest = (mm.group(1), mm.group(2)) if mm else (tag, "gfpgan_v1.4_w0.5")
            pairs[(scen, rest, seed)] = (u, f)
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranks", type=int, nargs="*", default=[1, 20, 50])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--duplicates", default=None)
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    dup = set(pd.read_csv(args.duplicates, dtype=str).probe_id) if args.duplicates else set()
    pairs = load_pairs(Path(args.per_probe), args.synth)
    rows = []; pooled = defaultdict(list)
    for (scen, rest, seed), (fu, fr) in sorted(pairs.items()):
        u = pd.read_csv(fu, dtype={"probe_id": str, "true_id": str}).set_index("probe_id")
        r = pd.read_csv(fr, dtype={"probe_id": str, "true_id": str}).set_index("probe_id")
        common = u.index.intersection(r.index); assert len(common) == len(u) == len(r)
        ident = u.loc[common, "true_id"].values
        if args.synth:   # identity = LFW person name prefix of the image id
            ident = np.array([c.split("__")[0] for c in common])
        for excl, label in ((False, "all"), (True, "no_duplicates")):
            if excl and not dup: continue
            keep = ~np.isin(np.array(common), list(dup)) if excl else np.ones(len(common), bool)
            for k in args.ranks:
                d = ((r.loc[common, "rank_of_true"].values <= k).astype(float) - (u.loc[common, "rank_of_true"].values <= k).astype(float))[keep]
                m, lo, hi = cluster_boot(d, ident[keep], args.n_boot, rng)
                rows.append(dict(population="seed", scenario=scen, restorer=rest, seed=seed, rank=k, probes=label,
                                 n_probe=int(keep.sum()), n_identity=len(np.unique(ident[keep])), delta_pp=m, ci_lo=lo, ci_hi=hi,
                                 excludes_zero=bool(lo > 0 or hi < 0)))
                pooled[(scen, rest, k, label)].append((d, ident[keep]))
    for (scen, rest, k, label), lst in pooled.items():
        if len(lst) < 2: continue
        d = np.mean([x[0] for x in lst], 0); ident = lst[0][1]
        m, lo, hi = cluster_boot(d, ident, args.n_boot, rng)
        rows.append(dict(population="seed_pooled", scenario=scen, restorer=rest, seed=len(lst), rank=k, probes=label,
                         n_probe=len(d), n_identity=len(np.unique(ident)), delta_pp=m, ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    df = pd.DataFrame(rows); Path(args.out).parent.mkdir(parents=True, exist_ok=True); df.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(df[(df["rank"] == 1)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
