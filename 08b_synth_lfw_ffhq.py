#!/usr/bin/env python
"""Step 8b — Controlled multi-resolution experiment, revised:
original LFW images → 5-landmark detection at full resolution → FFHQ-template 512 ground truth (restorers' frame)
and ArcFace-template 112 ground truth (recogniser's frame) → degradation of the 512 face to N px (shortest side).
Identities are the true LFW person names (two images per person, persons with >= 2 images).

    synth2/gt112/<id>__<stem>.png            ArcFace-template ground truth (gallery for cross-resolution identification)
    synth2/gt512/<id>__<stem>.png            FFHQ-template ground truth
    synth2/<N>px__lr_native/<id>__<stem>.png N-px degraded face in the FFHQ frame (input to 02c)
    synth2/degradation_params.csv, synth2/selection.csv, landmarks.csv
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common.io_utils import read_rgb, resize, write_rgb, write_run_meta

al = importlib.import_module("02b_align_restore")
s8 = importlib.import_module("08_synthetic_degradation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lfw-dir", default="datasets/lfw_original/lfw")
    ap.add_argument("--n-ident", type=int, default=1000)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    ap.add_argument("--sigma", type=float, nargs=2, default=[0.2, 3.0])
    ap.add_argument("--noise", type=float, nargs=2, default=[0.0, 15.0])
    ap.add_argument("--jpeg", type=int, nargs=2, default=[60, 100])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth2")
    args = ap.parse_args()
    out = Path(args.out); rng = np.random.default_rng(args.seed)
    lm = al.Landmarker(up=1, min_face=40)

    persons = sorted(p for p in Path(args.lfw_dir).iterdir() if p.is_dir() and len(list(p.glob("*.jpg"))) >= 2)
    sel, gt_rows, params, lmrows = [], [], [], []
    cond_rows = {s: [] for s in args.sizes}
    pbar = tqdm(persons, desc="persons")
    for person in pbar:
        if len(sel) >= 2 * args.n_ident:
            break
        imgs = sorted(person.glob("*.jpg"))[:4]
        got = []
        for p in imgs:
            img = read_rgb(p); pts, _ = lm(img)
            if pts is None:
                continue
            got.append((p, img, pts))
            if len(got) == 2:
                break
        if len(got) < 2:
            continue
        for p, img, pts in got:
            iid = f"{person.name}__{p.stem}"
            gt512 = al.warp(img, pts, al.FFHQ512, 512); gt112 = al.ffhq_to_arc(gt512)
            write_rgb(out / "gt512" / f"{iid}.png", gt512); write_rgb(out / "gt112" / f"{iid}.png", gt112)
            gt_rows.append(dict(image_id=iid, identity=person.name, status="ok", path=str(out / "gt112" / f"{iid}.png")))
            lmrows.append(dict(image_id=iid, **{f"p{i}{a}": float(pts[i][j]) for i in range(5) for j, a in enumerate("xy")}))
            for s in args.sizes:
                lr, prm = s8.degrade(gt512, s, rng, args.sigma, args.noise, args.jpeg, "area")
                nat = out / f"{s}px__lr_native" / f"{iid}.png"; write_rgb(nat, lr)
                params.append(dict(image_id=iid, **prm))
                cond_rows[s].append(dict(image_id=iid, identity=person.name, status="ok", path=str(nat), src_h=lr.shape[0], src_w=lr.shape[1]))
            sel.append(iid)
        pbar.set_postfix(images=len(sel))
    pd.DataFrame(gt_rows).to_csv(out / "gt112" / "manifest.csv", index=False)
    pd.DataFrame(gt_rows).assign(path=lambda d: d.path.str.replace("gt112", "gt512")).to_csv(out / "gt512" / "manifest.csv", index=False)
    pd.DataFrame(params).to_csv(out / "degradation_params.csv", index=False)
    pd.DataFrame(lmrows).to_csv(out / "landmarks.csv", index=False)
    for s in args.sizes:
        d = pd.DataFrame(cond_rows[s]); d.to_csv(out / f"{s}px__lr_native" / "manifest.csv", index=False)
        d[["image_id", "path", "identity"]].to_csv(out / f"{s}px__lr_native" / "index.csv", index=False)
    write_run_meta(out, vars(args), {"n_images": len(sel), "n_identities": len(sel) // 2, "frame": "FFHQ 512 template; GT112 = fixed FFHQ→ArcFace warp"})
    print(f"wrote {len(sel)} images / {len(sel)//2} identities, sizes {args.sizes}")


if __name__ == "__main__":
    main()
