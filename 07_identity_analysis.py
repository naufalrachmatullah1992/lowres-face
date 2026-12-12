#!/usr/bin/env python
"""Step 7 — Identity-oriented analysis of restoration.

Computed with a FROZEN recogniser (not the fine-tuned one) and, to avoid
circularity with GFP-GAN's ArcFace identity loss, ideally also with an
independent recogniser (pass --backbone-arch/--checkpoint of AdaFace/MagFace
IResNet weights; the IResNet layout is shared).

  (1) Embedding drift        cos(f(unrestored_i), f(restored_i)) per image
  (2) Genuine / impostor     probe-vs-gallery score distributions, d', EER, TAR@FAR
  (3) IDS / Deg vs. GT       on synthetic data with HR ground truth (--gt-dir)
  (4) Flip analysis          correct↔incorrect transitions from two per-probe CSVs
  (5) Correlation            Spearman between ΔIQA (from step 6) and Δcos / Δrank per image

    python 07_identity_analysis.py --checkpoint weights/ms1mv3_arcface_r50/backbone.pth --backbone r50 \
        --unrestored-probe conditions/probe__none --restored-probe conditions/probe__gfpgan_v1.4_w0.5 \
        --unrestored-gallery conditions/gallery__none --restored-gallery conditions/gallery__gfpgan_v1.4_w0.5 \
        --per-probe-u results/per_probe/S6_seed0_unrestored.csv --per-probe-r results/per_probe/S6_seed0_restored.csv \
        --iqa results/iqa_tinyface/per_image.csv --out results/identity_S6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, Dataset

from common.arcface import cosine_matrix, extract_embeddings
from common.io_utils import read_rgb, to_tensor_arcface, write_run_meta
from common.iresnet import get_backbone


class DirDataset(Dataset):
    def __init__(self, d, ids=None):
        self.dir = Path(d)
        man = pd.read_csv(self.dir / "manifest.csv", dtype={"image_id": str, "identity": str})
        man = man[man.status == "ok"]
        if ids is not None:
            man = man[man.image_id.isin(ids)]
        self.man = man.sort_values("image_id").reset_index(drop=True)

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        return to_tensor_arcface(read_rgb(self.dir / f"{self.man.image_id[i]}.png"))


def embed(net, d, device, ids=None):
    ds = DirDataset(d, ids)
    e = extract_embeddings(net, DataLoader(ds, batch_size=256, num_workers=4), device)
    return ds.man, e


def d_prime(gen, imp):
    return float(abs(gen.mean() - imp.mean()) / np.sqrt((gen.var() + imp.var()) / 2))


def eer_tar(gen, imp, fars=(1e-2, 1e-3, 1e-4)):
    y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    s = np.r_[gen, imp]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    out = {"eer": float((fpr[i] + fnr[i]) / 2)}
    for far in fars:
        out[f"tar@far{far:g}"] = float(np.interp(far, fpr, tpr))
    return out


def genuine_impostor(ep, pid, eg, gid, max_impostor=2_000_000, seed=0):
    sims = cosine_matrix(ep, eg)
    same = pid[:, None] == gid[None, :]
    gen = sims[same]
    imp = sims[~same]
    if len(imp) > max_impostor:
        rng = np.random.default_rng(seed)
        imp = rng.choice(imp, max_impostor, replace=False)
    return gen, imp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="frozen recogniser weights (IResNet layout)")
    ap.add_argument("--backbone", default="r50")
    ap.add_argument("--recognizer-name", default="arcface_ms1mv3_r50", help="label written to outputs")
    ap.add_argument("--unrestored-probe", required=True)
    ap.add_argument("--restored-probe", required=True)
    ap.add_argument("--unrestored-gallery", default=None)
    ap.add_argument("--restored-gallery", default=None)
    ap.add_argument("--gt-dir", default=None, help="HR ground-truth condition dir (synthetic data) for IDS/Deg")
    ap.add_argument("--per-probe-u", default=None)
    ap.add_argument("--per-probe-r", default=None)
    ap.add_argument("--iqa", default=None, help="per_image.csv from step 6 (needs both conditions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    net = get_backbone(args.backbone, args.checkpoint).to(dev).eval()

    # (1) embedding drift on probes (identical image sets enforced)
    ok = lambda d: set(pd.read_csv(Path(d) / "manifest.csv", dtype={"image_id": str, "identity": str}).query("status == 'ok'").image_id)
    common_ids = ok(args.unrestored_probe) & ok(args.restored_probe)
    mu, eu = embed(net, args.unrestored_probe, dev, ids=common_ids)
    mr, er = embed(net, args.restored_probe, dev, ids=common_ids)
    assert (mu.image_id.values == mr.image_id.values).all(), "probe sets differ between conditions"
    drift = (eu * er).sum(1)
    per_img = pd.DataFrame({"image_id": mu.image_id, "identity": mu.identity, "cos_unrestored_vs_restored": drift})
    summary = {"recognizer": args.recognizer_name, "n_images": len(per_img),
               "drift_cos_mean": float(drift.mean()), "drift_cos_std": float(drift.std()),
               "drift_cos_p05": float(np.percentile(drift, 5))}

    # (2) genuine/impostor on probe-vs-gallery, both conditions
    if args.unrestored_gallery and args.restored_gallery:
        for tag, pdir, gdir, ep in (("unrestored", args.unrestored_probe, args.unrestored_gallery, eu),
                                    ("restored", args.restored_probe, args.restored_gallery, er)):
            mg, eg = embed(net, gdir, dev)
            gen, imp = genuine_impostor(ep, mu.identity.values, eg, mg.identity.values)
            m = eer_tar(gen, imp)
            summary.update({f"{tag}_dprime": d_prime(gen, imp), f"{tag}_genuine_mean": float(gen.mean()),
                            f"{tag}_impostor_mean": float(imp.mean()), **{f"{tag}_{k}": v for k, v in m.items()}})
            np.save(out / f"genuine_{tag}.npy", gen); np.save(out / f"impostor_{tag}.npy", imp[:200000])
            # per-probe genuine score (max over gallery entries of the true identity)
            sims = cosine_matrix(ep, eg)
            same = mu.identity.values[:, None] == mg.identity.values[None, :]
            per_img[f"genuine_max_{tag}"] = np.where(same, sims, -np.inf).max(1)
        per_img["delta_genuine"] = per_img["genuine_max_restored"] - per_img["genuine_max_unrestored"]

    # (3) IDS/Deg against HR ground truth (synthetic experiment)
    if args.gt_dir:
        mg, egt = embed(net, args.gt_dir, dev, ids=set(mu.image_id))
        assert (mg.image_id.values == mu.image_id.values).all()
        for tag, e in (("unrestored", eu), ("restored", er)):
            cos = np.clip((e * egt).sum(1), -1, 1)
            per_img[f"ids_{tag}"] = cos
            per_img[f"deg_{tag}"] = np.degrees(np.arccos(cos))
            summary[f"{tag}_IDS_mean"] = float(cos.mean()); summary[f"{tag}_Deg_mean"] = float(np.degrees(np.arccos(cos)).mean())

    # (4) flip analysis
    if args.per_probe_u and args.per_probe_r:
        u = pd.read_csv(args.per_probe_u).set_index("probe_id"); r = pd.read_csv(args.per_probe_r).set_index("probe_id")
        common = u.index.intersection(r.index)
        cu, cr = u.loc[common, "rank_of_true"] == 1, r.loc[common, "rank_of_true"] == 1
        summary.update({"flip_wrong_to_correct": int((~cu & cr).sum()), "flip_correct_to_wrong": int((cu & ~cr).sum()),
                        "both_correct": int((cu & cr).sum()), "both_wrong": int((~cu & ~cr).sum())})
        per_img = per_img.merge(pd.DataFrame({"image_id": common, "rank_unrestored": u.loc[common, "rank_of_true"].values,
                                              "rank_restored": r.loc[common, "rank_of_true"].values}), on="image_id", how="left")
        per_img["delta_log_rank"] = np.log(per_img.rank_unrestored) - np.log(per_img.rank_restored)  # >0 = improved
        # hardest failures for the qualitative figure
        per_img.sort_values("delta_log_rank").head(30)[["image_id", "identity", "rank_unrestored", "rank_restored"]] \
            .to_csv(out / "worst_flips_for_figure.csv", index=False)

    # (5) correlation ΔIQA vs Δidentity
    if args.iqa:
        iqa = pd.read_csv(args.iqa)
        conds = iqa.condition.unique()
        cu_name = next((c for c in conds if Path(args.unrestored_probe).name == c), None)
        cr_name = next((c for c in conds if Path(args.restored_probe).name == c), None)
        if cu_name and cr_name:
            a = iqa[iqa.condition == cu_name].set_index("image_id"); b = iqa[iqa.condition == cr_name].set_index("image_id")
            mcols = [c for c in iqa.columns if c not in ("condition", "image_id")]
            corr = []
            for m in mcols:
                d_iqa = (b[m] - a[m]).rename(f"delta_{m}")
                merged = per_img.set_index("image_id").join(d_iqa, how="inner")
                for target in ("delta_genuine", "delta_log_rank", "cos_unrestored_vs_restored"):
                    if target in merged:
                        rho, p = stats.spearmanr(merged[f"delta_{m}"], merged[target], nan_policy="omit")
                        corr.append(dict(iqa_metric=m, target=target, n=int(merged[[f"delta_{m}", target]].dropna().shape[0]),
                                         spearman_rho=rho, p=p))
            pd.DataFrame(corr).to_csv(out / "correlation_iqa_vs_identity.csv", index=False)

    per_img.to_csv(out / "per_image.csv", index=False)
    pd.Series(summary).to_csv(out / "summary.csv")
    write_run_meta(out, vars(args))
    for k, v in summary.items():
        print(f"{k:32s} {v}")


if __name__ == "__main__":
    main()
