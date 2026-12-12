#!/usr/bin/env python
"""Step 4 — Closed-set identification with machine-readable per-probe outputs.

    python 04_eval_identification.py --checkpoint runs/S3/seed0/best.pth --backbone r50 \
        --probe-dir conditions/probe__gfpgan_v1.4_w0.5 --gallery-dir conditions/gallery__gfpgan_v1.4_w0.5 \
        --scenario S3 --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input restored \
        --out results/

Writes:
    results/per_probe/<scenario>_seed<k>_<test_input>.csv   probe_id, true_id, rank_of_true, top50_ids, top50_scores
    results/cmc/<...>.npy                                    CMC curve, ranks 1..50
    results/results.csv                                      one row per evaluation  ← the ONLY source for tables

Rank-K = % of probes whose correct identity appears within the top-K gallery
entries (distractors included in the gallery).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from common.arcface import cosine_matrix, extract_embeddings, rank_of_true_identity
from common.io_utils import append_results_row, read_rgb, to_tensor_arcface, write_run_meta
from common.iresnet import get_backbone


class DirDataset(Dataset):
    def __init__(self, cond_dir):
        self.dir = Path(cond_dir)
        man = pd.read_csv(self.dir / "manifest.csv", dtype={"image_id": str, "identity": str})
        self.man = man[man.status == "ok"].reset_index(drop=True)

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        return to_tensor_arcface(read_rgb(self.dir / f"{self.man.image_id[i]}.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--backbone", default="r50")
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--gallery-dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--restorer", required=True, help="restorer used for the restored condition (or none)")
    ap.add_argument("--train-input", required=True, choices=["unrestored", "restored"])
    ap.add_argument("--test-input", required=True, choices=["unrestored", "restored"])
    ap.add_argument("--lr", type=float, default=float("nan"))
    ap.add_argument("--flip-tta", action="store_true")
    ap.add_argument("--max-rank", type=int, default=50)
    ap.add_argument("--exclude-self", action="store_true",
                    help="ignore gallery entries with the same image_id as the probe (cross-resolution protocols with the HR original in the gallery)")
    ap.add_argument("--exclude-distractors", action="store_true",
                    help="drop gallery entries whose identity starts with 'distractor_' (non-standard, mates-only protocol)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    net = get_backbone(args.backbone, None).to(device)
    net.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)

    probe, gallery = DirDataset(args.probe_dir), DirDataset(args.gallery_dir)
    if args.exclude_distractors:
        gallery.man = gallery.man[~gallery.man.identity.str.startswith("distractor_")].reset_index(drop=True)
    mk = lambda ds: DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)
    ep = extract_embeddings(net, mk(probe), device, args.flip_tta)
    eg = extract_embeddings(net, mk(gallery), device, args.flip_tta)

    pid, gid = probe.man.identity.values, gallery.man.identity.values
    sims = cosine_matrix(ep, eg)
    if args.exclude_self:
        gpos = {g: j for j, g in enumerate(gallery.man.image_id.values)}
        for i, p in enumerate(probe.man.image_id.values):
            if p in gpos:
                sims[i, gpos[p]] = -2.0
    ranks = rank_of_true_identity(sims, pid, gid)
    top = np.argsort(-sims, axis=1)[:, :args.max_rank]

    tag = f"{args.scenario}_seed{args.seed}_{args.test_input}"
    out = Path(args.out)
    (out / "per_probe").mkdir(parents=True, exist_ok=True)
    (out / "cmc").mkdir(parents=True, exist_ok=True)
    pp = pd.DataFrame({
        "probe_id": probe.man.image_id.values, "true_id": pid, "rank_of_true": ranks,
        "top50_ids": ["|".join(map(str, gid[t])) for t in top],
        "top50_scores": ["|".join(f"{s:.5f}" for s in np.take_along_axis(sims, top, 1)[i]) for i, t in enumerate(top)],
    })
    pp.to_csv(out / "per_probe" / f"{tag}.csv", index=False)
    cmc = np.array([(ranks <= k).mean() * 100 for k in range(1, args.max_rank + 1)])
    np.save(out / "cmc" / f"{tag}.npy", cmc)

    n_dis = int(gallery.man.is_distractor.sum()) if "is_distractor" in gallery.man.columns \
        else int(gallery.man.identity.str.startswith("distractor_").sum())
    row = {
        "scenario": args.scenario, "seed": args.seed, "lr": args.lr, "restorer": args.restorer,
        "train_input": args.train_input, "test_input": args.test_input,
        "rank1": cmc[0], "rank5": cmc[4], "rank10": cmc[9], "rank20": cmc[19], "rank50": cmc[args.max_rank - 1],
        "n_probe": len(probe), "n_gallery": len(gallery), "n_distractor": n_dis,
        "checkpoint": args.checkpoint, "probe_dir": args.probe_dir, "gallery_dir": args.gallery_dir,
        "flip_tta": args.flip_tta, "exclude_distractors": args.exclude_distractors, "exclude_self": args.exclude_self,
    }
    append_results_row(out / "results.csv", row)
    write_run_meta(out / "meta" / tag, vars(args))
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k.startswith("rank") or k.startswith("n_")})


if __name__ == "__main__":
    main()
