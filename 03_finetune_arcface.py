#!/usr/bin/env python
"""Step 3 — ArcFace fine-tuning with complete, logged configuration and
validation-based checkpoint selection.

    python 03_finetune_arcface.py --config configs/S3.yaml \
        --train-dir conditions/train__none --val-dir conditions/val__none \
        --out runs/S3 --seeds 0 1 2 3 4

Outputs per seed:  runs/<name>/seed<k>/{best.pth,last.pth,log.csv,run_meta.json}

Validation metric: closed-set Rank-1 on the identity-disjoint validation split
(one gallery image per identity, the rest as probes).  The test set is never
touched here.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from common.arcface import ArcMarginProduct, cosine_matrix, extract_embeddings, rank_of_true_identity
from common.io_utils import read_rgb, seed_everything, to_tensor_arcface, write_run_meta
from common.iresnet import get_backbone


class CondDataset(Dataset):
    """Reads 112x112 crops from a condition directory produced by step 2."""

    def __init__(self, cond_dir: str, hflip: bool = False, label_map: dict | None = None):
        man = pd.read_csv(Path(cond_dir) / "manifest.csv", dtype={"image_id": str, "identity": str})
        self.man = man[man.status == "ok"].reset_index(drop=True)
        self.dir = Path(cond_dir)
        self.hflip = hflip
        self.ids = sorted(self.man.identity.unique())
        self.label_map = label_map or {k: i for i, k in enumerate(self.ids)}

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        r = self.man.iloc[i]
        img = read_rgb(self.dir / f"{r.image_id}.png")
        if self.hflip and np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
        return to_tensor_arcface(img), self.label_map.get(r.identity, -1)


def val_rank1(backbone, val_ds: CondDataset, device, batch=128) -> float:
    """Identity-disjoint validation: first image per identity → gallery."""
    man = val_ds.man
    first = man.groupby("identity").head(1).index
    g_idx = np.array(sorted(first)); p_idx = np.array(sorted(set(man.index) - set(first)))
    loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=4)
    emb = extract_embeddings(backbone, loader, device)
    sims = cosine_matrix(emb[p_idx], emb[g_idx])
    ranks = rank_of_true_identity(sims, man.identity.values[p_idx], man.identity.values[g_idx])
    return float((ranks == 1).mean() * 100)


def lr_at(cfg, epoch, it, iters_per_epoch, base):
    total = cfg["epochs"] * iters_per_epoch
    cur = epoch * iters_per_epoch + it
    warm = cfg.get("warmup_epochs", 0) * iters_per_epoch
    if cur < warm:
        return base * (cur + 1) / warm
    if cfg["lr_schedule"] == "constant":
        return base
    if cfg["lr_schedule"] == "step":
        return base * (0.1 ** (epoch // max(1, cfg["epochs"] // 3)))
    if cfg["lr_schedule"] == "cosine":
        return 0.5 * base * (1 + math.cos(math.pi * (cur - warm) / max(1, total - warm)))
    raise ValueError(cfg["lr_schedule"])


def train_one(cfg, train_dir, val_dir, out_dir: Path, seed: int, device: str):
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = CondDataset(train_dir, hflip=cfg["augment"].get("hflip", True))
    val_ds = CondDataset(val_dir)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=4,
                        drop_last=True, generator=g)

    backbone = get_backbone(cfg["backbone"], cfg.get("pretrained"), cfg.get("fp16", False)).to(device)
    head = ArcMarginProduct(cfg["embedding_dim"], len(train_ds.ids), cfg["margin_s"], cfg["margin_m"]).to(device)
    for name in cfg.get("freeze_layers", []):
        for p in getattr(backbone, name).parameters():
            p.requires_grad = False
    params = [{"params": [p for p in backbone.parameters() if p.requires_grad], "lr": cfg["lr_backbone"]},
              {"params": head.parameters(), "lr": cfg["lr_head"]}]
    opt = torch.optim.SGD(params, momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])

    log, best = [], (-1.0, -1)
    for epoch in range(cfg["epochs"]):
        backbone.train()
        if cfg.get("freeze_bn"):
            for m in backbone.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.eval()
        tot, n = 0.0, 0
        for it, (x, y) in enumerate(loader):
            for gi, grp in enumerate(opt.param_groups):
                grp["lr"] = lr_at(cfg, epoch, it, len(loader), cfg["lr_backbone"] if gi == 0 else cfg["lr_head"])
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(head(backbone(x), y), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        r1 = val_rank1(backbone, val_ds, device)
        log.append({"epoch": epoch + 1, "train_loss": tot / n, "val_rank1": r1, "lr_backbone": opt.param_groups[0]["lr"]})
        pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
        print(f"seed{seed} epoch {epoch+1}/{cfg['epochs']} loss={tot/n:.4f} val_rank1={r1:.2f}")
        torch.save(backbone.state_dict(), out_dir / "last.pth")
        if r1 > best[0]:
            best = (r1, epoch + 1)
            torch.save(backbone.state_dict(), out_dir / "best.pth")
    sel = "best.pth" if cfg["checkpoint_selection"] == "best_val_rank1" else "last.pth"
    write_run_meta(out_dir, cfg, {"seed": seed, "train_dir": train_dir, "val_dir": val_dir,
                                  "n_train_images": len(train_ds), "n_train_identities": len(train_ds.ids),
                                  "n_val_images": len(val_ds), "n_val_identities": len(val_ds.ids),
                                  "selected_checkpoint": sel, "best_val_rank1": best[0], "best_epoch": best[1]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override seeds in config")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    for s in seeds:
        train_one(cfg, args.train_dir, args.val_dir, Path(args.out) / f"seed{s}", s, args.device)


if __name__ == "__main__":
    main()
