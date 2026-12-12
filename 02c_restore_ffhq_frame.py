#!/usr/bin/env python
"""Step 2c — Restore N-px faces that live in the FFHQ-template frame (output of 08b), then map to the ArcFace 112 frame.

    none        : LR → 512 bicubic → FFHQ→ArcFace warp → 112
    gfpgan/codeformer : LR → 512 bicubic → restorer (aligned mode, valid here) → FFHQ→ArcFace warp → 112
    realesrgan  : LR → ×4 → 512 bicubic → FFHQ→ArcFace warp → 112
Writes <out>/index__<restorer>/ with manifest.csv (compatible with steps 4, 6, 7).
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common.io_utils import load_index, read_rgb, resize, write_rgb, write_run_meta

al = importlib.import_module("02b_align_restore")
s2 = importlib.import_module("02_preprocess_restore")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--restorer", default="none", choices=["none", "gfpgan", "realesrgan", "codeformer"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--gfpgan-version", default="1.4")
    ap.add_argument("--fidelity-weight", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.restorer == "none":
        restorer = s2.NoRestorer()
    elif args.restorer == "gfpgan":
        restorer = s2.GFPGANRestorer(args.weights, args.gfpgan_version, args.fidelity_weight, args.device)
    elif args.restorer == "realesrgan":
        restorer = s2.RealESRGANRestorer(args.weights, args.device)
    else:
        restorer = s2.CodeFormerRestorer(args.fidelity_weight, args.device)
    df = load_index(args.index)
    out_dir = Path(args.out) / f"index__{restorer.name}"; out_dir.mkdir(parents=True, exist_ok=True)
    rows, pending = [], []
    tmp_root = Path(args.out) / "_tmp_codeformer" / out_dir.name

    def flush():
        if not pending:
            return
        tmp_in, tmp_out = (tmp_root / "in").resolve(), (tmp_root / "out").resolve()
        shutil.rmtree(tmp_root, ignore_errors=True); tmp_in.mkdir(parents=True)
        for iid, img512 in pending:
            write_rgb(tmp_in / f"{iid}.png", img512)
        res = restorer.batch(tmp_in, tmp_out)
        for iid, _ in pending:
            write_rgb(out_dir / f"{iid}.png", al.ffhq_to_arc(read_rgb(res / f"{iid}.png")))
        pending.clear(); shutil.rmtree(tmp_root, ignore_errors=True)

    for r in tqdm(df.itertuples(), total=len(df), desc=out_dir.name):
        lr = read_rgb(r.path)
        if args.restorer == "realesrgan":
            img512 = resize(restorer(lr), 512, "bicubic")
        else:
            img512 = resize(lr, 512, "bicubic")
            if args.restorer == "codeformer":
                pending.append((r.image_id, img512))
                if len(pending) >= args.chunk:
                    flush()
                rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=lr.shape[0], src_w=lr.shape[1], det_ok=1, det_fallback="", restorer=restorer.name, note="")); continue
            if args.restorer == "gfpgan":
                img512 = restorer(img512)
        write_rgb(out_dir / f"{r.image_id}.png", al.ffhq_to_arc(img512))
        rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=lr.shape[0], src_w=lr.shape[1], det_ok=1, det_fallback="", restorer=restorer.name, note=""))
    if args.restorer == "codeformer":
        flush()
    pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)
    write_run_meta(out_dir, vars(args), {"restorer_name": restorer.name})
    print(f"[{out_dir.name}] images={len(rows)}")


if __name__ == "__main__":
    main()
