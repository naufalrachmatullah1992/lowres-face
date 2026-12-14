#!/usr/bin/env python
"""Step 17 — Byte-identical probe/gallery pairs under each input condition (revision round 2, comment 1).

A probe that is byte-identical to a gallery image of its identity is guaranteed to be matched at Rank-1 only if both
copies are still identical after pre-processing.  For every condition this script compares the pre-processed probe
image with the pre-processed copy in the gallery and reports how many of the pairs are pixel-identical.

    python 17_duplicate_pairs.py --cond-root conditions --out results/duplicate_pairs.csv
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond-root", default="conditions")
    ap.add_argument("--probe-index", default="splits/probe.csv")
    ap.add_argument("--gallery-index", default="splits/gallery_match.csv")
    ap.add_argument("--conditions", nargs="+", default=["none", "gfpgan_v1.4_w0.5", "codeformer_w0.5", "realesrgan"])
    ap.add_argument("--out", default="results/duplicate_pairs.csv")
    args = ap.parse_args()
    pr = pd.read_csv(args.probe_index, dtype=str); gm = pd.read_csv(args.gallery_index, dtype=str)
    gh = {}
    for r in gm.itertuples():
        gh.setdefault(md5(r.path), []).append((r.image_id, r.identity))
    pairs = [(r.image_id, r.identity, gh[h]) for r in pr.itertuples() if (h := md5(r.path)) in gh]
    assert all(any(i == ident for _, i in gl) for _, ident, gl in pairs)
    rows = []; root = Path(args.cond_root)
    for cond in args.conditions:
        mad = []
        for pid, ident, gl in pairs:
            gid = next(g for g, i in gl if i == ident)
            a = np.asarray(Image.open(root / f"probe__{cond}" / f"{pid}.png").convert("RGB"), dtype=float)
            b = np.asarray(Image.open(root / f"gallery__{cond}" / f"{gid}.png").convert("RGB"), dtype=float)
            mad.append(float(np.abs(a - b).mean()))
        mad = np.array(mad)
        rows.append({"cond_root": args.cond_root, "condition": cond, "n_pairs": len(pairs), "n_pixel_identical": int((mad == 0).sum()),
                     "mean_abs_diff": float(mad.mean()), "max_abs_diff": float(mad.max())})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
