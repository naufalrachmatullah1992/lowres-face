#!/usr/bin/env python
"""Step 8 — Controlled multi-resolution degradation with ground truth.

HR aligned faces (e.g. LFW / CelebA 112x112 or larger) are degraded with the
GFP-GAN degradation model
        x = [ (y ⊛ k_sigma) ↓_r + n_delta ]_JPEG_q
to a chosen face size (shortest side in pixels), then stored as a *condition*
directory compatible with steps 2, 4, 6, 7.  All sampled parameters are saved
per image (degradation_params.csv) with a fixed seed.

    python 08_synthetic_degradation.py --hr-dir data/lfw_aligned_112 --sizes 8 12 16 24 32 \
        --out synth --seed 0
    → synth/gt/ (112x112 HR, manifest.csv)    synth/16px__lr/ (LR stored at 112x112 bicubic-upsampled)
      synth/16px__lr_native/ (true 16px files, for the restorers)

Then, e.g.:
    python 02_preprocess_restore.py --index synth/16px__lr_native/index.csv --restorer gfpgan ...
    python 06_iqa_metrics.py --dirs synth/16px__lr synth/16px__gfpgan --gt synth/gt --fr psnr ssim lpips
    python 07_identity_analysis.py --unrestored-probe synth/16px__lr --restored-probe synth/16px__gfpgan --gt-dir synth/gt ...
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.io_utils import list_images, read_rgb, resize, write_rgb, write_run_meta


def degrade(y: np.ndarray, size: int, rng: np.random.Generator, sigma_rng, noise_rng, jpeg_rng,
            interp_down: str):
    """Returns (lr_native, params). y is RGB uint8 (H,W,3), square."""
    sigma = float(rng.uniform(*sigma_rng))
    noise = float(rng.uniform(*noise_rng))
    q = int(rng.integers(jpeg_rng[0], jpeg_rng[1] + 1))
    k = int(2 * round(3 * sigma) + 1)
    x = cv2.GaussianBlur(y, (k, k), sigma) if sigma > 0 else y
    x = resize(x, size, interp_down)
    x = x.astype(np.float32) + rng.normal(0, noise, x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    x = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return x, {"sigma": sigma, "noise_std": noise, "jpeg_q": q, "size": size}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hr-dir", required=True, help="aligned HR faces; identity = parent folder or --id-regex on stem")
    ap.add_argument("--id-regex", default=None)
    ap.add_argument("--ann", default=None, help="verification annotation file '<label> <img1> <img2>' (insightface packs): "
                                                "positive pairs become identities (2 images each)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    ap.add_argument("--gt-size", type=int, default=112)
    ap.add_argument("--sigma", type=float, nargs=2, default=[0.2, 3.0], help="blur sigma range (GFP-GAN uses 0.2–10 at 512px)")
    ap.add_argument("--noise", type=float, nargs=2, default=[0.0, 15.0])
    ap.add_argument("--jpeg", type=int, nargs=2, default=[60, 100])
    ap.add_argument("--down-interp", default="area")
    ap.add_argument("--up-interp", default="bicubic", help="LR → 112 for the unrestored baseline")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth")
    args = ap.parse_args()

    out = Path(args.out); rng = np.random.default_rng(args.seed)
    if args.ann:
        paths, ids = [], []
        for k, line in enumerate(open(args.ann)):
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "1":
                for p in parts[1:3]:
                    paths.append(Path(args.hr_dir) / p); ids.append(f"pair{k:05d}")
    else:
        paths = list_images(args.hr_dir); ids = [None] * len(paths)
    if args.max_images:
        paths, ids = paths[:args.max_images], ids[:args.max_images]
    gt_rows, params = [], []
    cond_rows = {s: [] for s in args.sizes}

    for p, pid in zip(tqdm(paths), ids):
        ident = pid or (p.parent.name if not args.id_regex else re.match(args.id_regex, p.stem).group(1))
        y = resize(read_rgb(p), args.gt_size, "bicubic")
        iid = f"{ident}__{p.stem}"
        write_rgb(out / "gt" / f"{iid}.png", y)
        gt_rows.append(dict(image_id=iid, identity=ident, status="ok", path=str(out / "gt" / f"{iid}.png")))
        for s in args.sizes:
            lr, prm = degrade(y, s, rng, args.sigma, args.noise, args.jpeg, args.down_interp)
            nat = out / f"{s}px__lr_native" / f"{iid}.png"
            write_rgb(nat, lr)
            write_rgb(out / f"{s}px__lr" / f"{iid}.png", resize(lr, args.gt_size, args.up_interp))
            params.append(dict(image_id=iid, **prm))
            cond_rows[s].append(dict(image_id=iid, identity=ident, status="ok", path=str(nat),
                                     src_h=lr.shape[0], src_w=lr.shape[1], det_ok=None, det_fallback="", restorer="none", note=""))

    pd.DataFrame(gt_rows).to_csv(out / "gt" / "manifest.csv", index=False)
    pd.DataFrame(params).to_csv(out / "degradation_params.csv", index=False)
    for s in args.sizes:
        df = pd.DataFrame(cond_rows[s])
        df.to_csv(out / f"{s}px__lr" / "manifest.csv", index=False)
        df.to_csv(out / f"{s}px__lr_native" / "manifest.csv", index=False)
        df[["image_id", "path", "identity"]].to_csv(out / f"{s}px__lr_native" / "index.csv", index=False)
    write_run_meta(out, vars(args), {"n_images": len(paths), "degradation_model": "[(y*k_sigma)↓r + n_delta]_JPEG_q"})
    print(f"wrote {len(paths)} GT images and {len(args.sizes)} LR levels to {out}")


if __name__ == "__main__":
    main()
