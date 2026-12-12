#!/usr/bin/env python
"""Step 6 — Restoration quality beyond NIQE.

No-reference (real data such as TinyFace):  niqe, brisque, musiq, maniqa, clipiqa
Full-reference (synthetic data with GT):     psnr, ssim (Y channel), lpips, dists
Distribution:                                 fid / kid against a reference folder (e.g. FFHQ)

All images of every condition are resized to the SAME evaluation resolution with
the SAME interpolation before scoring (NIQE needs >= 96x96 patches; 20x16 inputs
cannot be scored natively — this is stated in the paper).

    # real data, several conditions, paired per image_id
    python 06_iqa_metrics.py --dirs conditions/probe__none conditions/probe__gfpgan_v1.4_w0.5 \
        --nr niqe brisque musiq maniqa clipiqa --eval-size 112 --out results/iqa_tinyface

    # synthetic data with ground truth
    python 06_iqa_metrics.py --dirs synth/16px__none synth/16px__gfpgan --gt synth/gt \
        --nr niqe musiq --fr psnr ssim lpips --eval-size 112 --out results/iqa_synth16

Outputs: per_image.csv (long format), summary.csv (mean ± std per condition),
         pairwise_wilcoxon.csv (condition vs. first condition, Holm-corrected).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from common.io_utils import list_images, read_rgb, resize, write_run_meta

LOWER_BETTER = {"niqe", "brisque", "lpips", "dists", "fid", "kid", "pi"}


def to_t(img_rgb, device):
    return torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)


def score_dir(d: Path, metrics_nr, metrics_fr, gt_dir, size, interp, device):
    rows = []
    gt_cache = {}
    for p in tqdm(list_images(d), desc=d.name):
        if p.name == "manifest.csv":
            continue
        img = resize(read_rgb(p), size, interp)
        x = to_t(img, device)
        row = {"condition": d.name, "image_id": p.stem}
        for name, m in metrics_nr.items():
            row[name] = float(m(x).item())
        if metrics_fr:
            gp = gt_cache.get(p.stem)
            if gp is None:
                cands = [q for q in (gt_dir / f"{p.stem}{ext}" for ext in (".png", ".jpg", ".jpeg")) if q.exists()]
                if not cands:
                    continue
                gp = gt_cache[p.stem] = cands[0]
            y = to_t(resize(read_rgb(gp), size, interp), device)
            for name, m in metrics_fr.items():
                row[name] = float(m(x, y).item())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="condition directories; the FIRST is the reference for paired tests")
    ap.add_argument("--gt", default=None, help="ground-truth directory for full-reference metrics")
    ap.add_argument("--nr", nargs="*", default=["niqe", "brisque", "musiq", "maniqa", "clipiqa"])
    ap.add_argument("--fr", nargs="*", default=[])
    ap.add_argument("--fid-ref", default=None, help="reference folder (e.g. FFHQ subset) to compute FID/KID per condition")
    ap.add_argument("--eval-size", type=int, default=112)
    ap.add_argument("--interp", default="bicubic")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    import pyiqa
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    nr = {m: pyiqa.create_metric(m, device=args.device) for m in args.nr}
    fr = {}
    for m in args.fr:
        kw = {"test_y_channel": True} if m in ("psnr", "ssim") else {}
        fr[m] = pyiqa.create_metric(m, device=args.device, **kw)
    gt_dir = Path(args.gt) if args.gt else None
    if fr and gt_dir is None:
        raise SystemExit("--fr metrics need --gt")

    rows = []
    for d in args.dirs:
        rows += score_dir(Path(d), nr, fr, gt_dir, args.eval_size, args.interp, args.device)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)

    metric_cols = [c for c in df.columns if c not in ("condition", "image_id")]
    summ = df.groupby("condition")[metric_cols].agg(["mean", "std", "count"])
    summ.to_csv(out / "summary.csv")

    # paired Wilcoxon vs. the first condition (same image_id)
    ref = Path(args.dirs[0]).name
    base = df[df.condition == ref].set_index("image_id")
    tests = []
    for cond in df.condition.unique():
        if cond == ref:
            continue
        cur = df[df.condition == cond].set_index("image_id")
        common = base.index.intersection(cur.index)
        for m in metric_cols:
            a, b = base.loc[common, m].values, cur.loc[common, m].values
            try:
                p = stats.wilcoxon(b, a).pvalue
            except ValueError:
                p = np.nan
            tests.append(dict(condition=cond, vs=ref, metric=m, n=len(common), delta_mean=(b - a).mean(),
                              better="lower" if m in LOWER_BETTER else "higher", wilcoxon_p=p))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = multipletests(tests.wilcoxon_p.fillna(1.0), method="holm")[1]
    tests.to_csv(out / "pairwise_wilcoxon.csv", index=False)

    if args.fid_ref:
        fid = pyiqa.create_metric("fid", device=args.device)
        frows = []
        for d in args.dirs:
            frows.append({"condition": Path(d).name, "fid": float(fid(d, args.fid_ref))})
        pd.DataFrame(frows).to_csv(out / "fid.csv", index=False)

    write_run_meta(out, vars(args), {"lower_better": sorted(LOWER_BETTER)})
    print(summ.round(4))
    if len(tests):
        print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
