#!/usr/bin/env python
"""Step 12 — Recompute Rank-K excluding probes that are byte-identical to a gallery image.

    python 12_exclude_duplicates.py --results results_lmk --probe-index splits/probe.csv --gallery-index splits/gallery_match.csv
Writes <results>/results_nodup.csv (same columns as results.csv + n_probe_excluded) and <results>/duplicates.csv.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--probe-index", default="splits/probe.csv")
    ap.add_argument("--gallery-index", default="splits/gallery_match.csv")
    args = ap.parse_args()
    R = Path(args.results)
    pr = pd.read_csv(args.probe_index, dtype=str); gm = pd.read_csv(args.gallery_index, dtype=str)
    gh = {}
    for r in gm.itertuples():
        gh.setdefault(md5(r.path), []).append(r.identity)
    dup = [r.image_id for r in pr.itertuples() if md5(r.path) in gh]
    pd.DataFrame({"probe_id": dup}).to_csv(R / "duplicates.csv", index=False)
    dup = set(dup)
    res = pd.read_csv(R / "results.csv"); rows = []
    for _, r in res.iterrows():
        tag = f"{r.scenario}_seed{int(r.seed)}_{r.test_input}"
        f = R / "per_probe" / f"{tag}.csv"
        if not f.exists():
            continue
        pp = pd.read_csv(f, dtype={"probe_id": str}); keep = pp[~pp.probe_id.isin(dup)]
        row = r.copy(); row["n_probe"] = len(keep); row["n_probe_excluded"] = len(pp) - len(keep)
        for k in (1, 5, 10, 20, 50):
            row[f"rank{k}"] = float((keep.rank_of_true <= k).mean() * 100)
        rows.append(row)
    out = pd.DataFrame(rows); out.to_csv(R / "results_nodup.csv", index=False)
    print(f"{len(dup)} duplicate probes excluded; wrote {len(out)} rows to {R/'results_nodup.csv'}")


if __name__ == "__main__":
    main()
