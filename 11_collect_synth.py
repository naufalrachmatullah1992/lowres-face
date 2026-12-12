#!/usr/bin/env python
"""Step 11 — Collect the multi-resolution synthetic experiment into one table for
`fig_resolution`.

Reads   results/iqa_synth_<N>px/summary.csv        (step 6: musiq, lpips, psnr, ...)
        results/identity_synth_<N>px_*/summary.csv (step 7: *_IDS_mean)
        results/results_synth.csv  (optional; rows with columns size_px, restorer, rank1)
Writes  results/synth_summary.csv  with columns size_px, restorer, metric, mean, std
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--metrics", nargs="*", default=["musiq", "lpips", "psnr", "niqe"])
    args = ap.parse_args()
    R = Path(args.results); rows = []

    for f in glob.glob(str(R / "iqa_synth_*px" / "summary.csv")):
        size = int(re.search(r"(\d+)px", f).group(1))
        df = pd.read_csv(f, header=[0, 1], index_col=0)
        for cond in df.index:
            restorer = str(cond).split("__")[-1]
            for m in args.metrics:
                if (m, "mean") in df.columns:
                    rows.append(dict(size_px=size, restorer=restorer, metric=m, mean=df.loc[cond, (m, "mean")], std=df.loc[cond, (m, "std")]))

    for f in glob.glob(str(R / "identity_synth_*px*" / "summary.csv")):
        size = int(re.search(r"(\d+)px", f).group(1))
        s = pd.read_csv(f, index_col=0).iloc[:, 0]
        for cond in ("unrestored", "restored"):
            if f"{cond}_IDS_mean" in s:
                restorer = "none" if cond == "unrestored" else Path(f).parent.name.split("_")[-1]
                rows.append(dict(size_px=size, restorer=restorer, metric="ids", mean=float(s[f"{cond}_IDS_mean"]), std=0.0))

    rs = R / "results_synth" / "results.csv"
    if not rs.exists():
        rs = R.parent / "results_synth" / "results.csv"   # run_full.sh writes it next to results/
    if rs.exists():
        d = pd.read_csv(rs)
        d["size_px"] = d.scenario.str.extract(r"(\d+)px").astype(int)
        d["restorer"] = d.apply(lambda r: "none" if r.test_input == "unrestored" else r.restorer, axis=1)
        g = d.groupby(["size_px", "restorer"]).rank1.agg(["mean", "std"]).reset_index()
        for _, r in g.iterrows():
            rows.append(dict(size_px=int(r.size_px), restorer=r.restorer, metric="rank1", mean=r["mean"], std=r["std"]))

    def canon(r):
        r = str(r)
        for k in ("gfpgan", "codeformer", "realesrgan"):
            if k in r:
                return k
        return "none"
    out = pd.DataFrame(rows)
    out["restorer"] = out.restorer.map(canon)
    out = out.drop_duplicates(["size_px", "restorer", "metric"])
    out.to_csv(R / "synth_summary.csv", index=False)
    print(out.to_string(index=False) if len(out) else "nothing collected")


if __name__ == "__main__":
    main()
