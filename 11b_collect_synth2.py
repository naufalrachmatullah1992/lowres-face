#!/usr/bin/env python
"""Collect the revised controlled experiment (results_synth2, both recognisers) into synth_summary.csv
columns: size_px, restorer, rec, metric, mean, std   (rec = arcface | adaface | '' for image-quality metrics)"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd


def canon(r):
    r = str(r)
    for k in ("gfpgan", "codeformer", "realesrgan"):
        if k in r:
            return k
    return "none"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results_synth2")
    args = ap.parse_args()
    R = Path(args.results); rows = []
    for f in glob.glob(str(R / "iqa_synth_*px" / "summary.csv")):
        size = int(re.search(r"(\d+)px", f).group(1)); df = pd.read_csv(f, header=[0, 1], index_col=0)
        for cond in df.index:
            for m in ("musiq", "lpips", "psnr", "niqe", "ssim"):
                if (m, "mean") in df.columns:
                    rows.append(dict(size_px=size, restorer=canon(cond), rec="", metric=m, mean=df.loc[cond, (m, "mean")], std=df.loc[cond, (m, "std")]))
    for f in glob.glob(str(R / "identity_*_*px_*" / "summary.csv")):
        name = Path(f).parent.name; m = re.match(r"identity_(\w+?)_(\d+)px_(.+)$", name)
        if not m:
            continue
        rec, size, cond = m.group(1), int(m.group(2)), m.group(3); s = pd.read_csv(f, index_col=0).iloc[:, 0]
        rows.append(dict(size_px=size, restorer=canon(cond), rec=rec, metric="ids", mean=float(s["restored_IDS_mean"]), std=0.0))
        rows.append(dict(size_px=size, restorer="none", rec=rec, metric="ids", mean=float(s["unrestored_IDS_mean"]), std=0.0))
    rs = R / "results.csv"
    if rs.exists():
        d = pd.read_csv(rs); d["size_px"] = d.scenario.str.extract(r"(\d+)px").astype(int); d["rec"] = d.scenario.str.extract(r"synth_\d+px_(\w+?)_")[0]
        d["restorer"] = d.apply(lambda r: "none" if r.test_input == "unrestored" else canon(r.restorer), axis=1)
        for _, r in d.iterrows():
            rows.append(dict(size_px=int(r.size_px), restorer=r.restorer, rec=r.rec, metric="rank1", mean=r.rank1, std=float("nan")))
    out = pd.DataFrame(rows).drop_duplicates(["size_px", "restorer", "rec", "metric"]); out.to_csv(R / "synth_summary.csv", index=False)
    print(out.pivot_table(index=["metric", "rec", "restorer"], columns="size_px", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
