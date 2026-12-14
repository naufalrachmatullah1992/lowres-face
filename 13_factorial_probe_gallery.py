#!/usr/bin/env python
"""Step 13 — Factorial probe/gallery restoration design (revision round 1; Reviewer 1 comment 1, Reviewer 2 comment 3).

Each condition directory (probe__none, gallery__<R>, ...) is read into RAM ONCE and embedded with every requested
checkpoint, so that the disk cost does not scale with the number of models.  For every model and restorer R the
four probe/gallery combinations are evaluated on the complete closed-set protocol:

    U/U  unrestored probe, unrestored gallery  (baseline)
    R/U  restored probe,   unrestored gallery  (fixed enrolled gallery: probe-side restoration only)
    U/R  unrestored probe, restored gallery    (gallery-side restoration only)
    R/R  restored probe,   restored gallery    (joint intervention of the main tables)

Per-probe ranks of all combinations are written for identity-clustered paired statistics (14_clustered_stats.py).
If the manifests carry `det_ok` (landmark-aligned pipeline) the script also reports Rank-K for probes with
successful / failed landmark detection and for a common successfully-aligned subset (det_ok probes vs det_ok
gallery entries only).  With --identity-tags, genuine/impostor statistics (d', EER, TAR@FAR) are computed for
U/U, R/U and R/R with an identity-clustered bootstrap (probe identities resampled; all probes of a drawn identity
enter the replicate).  Genuine pairs: every probe x labelled-gallery pair of the same identity; impostor pairs:
--n-impostor different-identity gallery entries per probe, drawn once with a fixed seed (equal weight per probe).
EER/TAR thresholds come from the empirical ROC of the same scores (descriptive, not an independent calibration).

    python 13_factorial_probe_gallery.py --cond-root conditions --restorers gfpgan_v1.4_w0.5 \
        --models arcface_frozen:r50:models/ms1mv3_arcface_r50_fp16.pth S7_std_seed0:r50:runs/S7_std/seed0/best.pth \
        --identity-tags arcface_frozen --out results_factorial --emb-cache emb_cache
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, Dataset

from common.arcface import cosine_matrix
from common.io_utils import append_results_row, read_rgb, write_run_meta
from common.iresnet import get_backbone


class RawDataset(Dataset):
    def __init__(self, cond_dir):
        self.dir = Path(cond_dir)
        man = pd.read_csv(self.dir / "manifest.csv", dtype={"image_id": str, "identity": str})
        self.man = man[man.status == "ok"].reset_index(drop=True)

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        return torch.from_numpy(np.ascontiguousarray(read_rgb(self.dir / f"{self.man.image_id[i]}.png")))  # H,W,3 uint8


def load_images(cond_dir, workers=6):
    ds = RawDataset(cond_dir); t0 = time.time()
    arr = np.empty((len(ds), 112, 112, 3), np.uint8); i = 0
    for b in DataLoader(ds, batch_size=256, shuffle=False, num_workers=workers):
        arr[i:i + len(b)] = b.numpy(); i += len(b)
    print(f"  loaded {Path(cond_dir).name}: {len(ds)} images in {time.time()-t0:.0f}s", flush=True)
    return ds.man, arr


@torch.no_grad()
def embed_array(net, arr, device, bs=256):
    """L2-normalised embeddings, bit-identical to common.arcface.extract_embeddings as called by 04_eval_identification.py.

    The pixels are normalised on the CPU exactly as in common.io_utils.to_tensor_arcface, and the batch is a contiguous
    NCHW tensor of the same batch size (256).  This matters: normalising on the GPU differs from the CPU in the last bit
    for some pixels, and the TF32 convolutions that PyTorch enables by default on recent GPUs amplify that to ~2e-4 in the
    embedding, which is enough to change the rank of one or two near-tied probes per evaluation."""
    out = []
    for i in range(0, len(arr), bs):
        t = torch.from_numpy(arr[i:i + bs]).permute(0, 3, 1, 2).contiguous().float()
        e = net(((t - 127.5) / 127.5).to(device))
        if isinstance(e, (tuple, list)):
            e = e[0]
        out.append(F.normalize(e).cpu())
    return torch.cat(out).numpy()


def load_model(backbone, ckpt, device):
    net = get_backbone(backbone, None).to(device)
    sd = torch.load(ckpt, map_location=device); sd = sd["state_dict"] if "state_dict" in sd else sd
    net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return net.eval()


def sims_matrix(ep, eg, device=None):
    """(n_probe, n_gallery) float32 cosine similarities, computed as in 04_eval_identification.py (CPU, one product)."""
    return cosine_matrix(ep, eg)


def ranks_from_sims(sims, pid, gid, gmask=None):
    """1-based rank of the best-scoring gallery entry with the probe's identity, identical to
    common.arcface.rank_of_true_identity: the number of gallery entries with a strictly higher score plus one; if another
    identity ties exactly with the best mate, the order of the tied entries is that of np.argsort, as in the main
    evaluation."""
    if gmask is not None:
        sims, gid = sims[:, gmask], gid[gmask]
    same = pid[:, None] == gid[None, :]
    s_true = np.where(same, sims, -np.inf).max(1)
    r = 1 + (sims > s_true[:, None]).sum(1)
    tied = ((sims == s_true[:, None]) & ~same).any(1) & np.isfinite(s_true)
    for i in np.nonzero(tied)[0]:
        r[i] = np.nonzero(gid[np.argsort(-sims[i])] == pid[i])[0][0] + 1
    r[~np.isfinite(s_true)] = np.iinfo(np.int32).max
    return r


def rank_k(ranks, ks=(1, 5, 10, 20, 50)):
    return {f"rank{k}": float((ranks <= k).mean() * 100) for k in ks}


def d_prime(gen, imp):
    return float((gen.mean() - imp.mean()) / np.sqrt((gen.var(ddof=1) + imp.var(ddof=1)) / 2))


def roc_stats(gen, imp, fars=(1e-2, 1e-3)):
    y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]; s = np.r_[gen, imp]
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    out = {"eer": float((fpr[i] + fnr[i]) / 2) * 100}
    for far in fars:
        out[f"tar_far{far:g}"] = float(np.interp(far, fpr, tpr)) * 100
    return out


def identity_stats(sims, pid, gid, n_imp, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    same = pid[:, None] == gid[None, :]
    gen_per, imp_per = [], []
    for i in range(len(pid)):
        gen_per.append(sims[i, same[i]])
        cand = np.flatnonzero(~same[i]); imp_per.append(sims[i, rng.choice(cand, n_imp, replace=False)])

    def stats_of(idx):
        gen = np.concatenate([gen_per[i] for i in idx]); imp = np.concatenate([imp_per[i] for i in idx])
        return {"dprime": d_prime(gen, imp), **roc_stats(gen, imp), "n_genuine": len(gen), "n_impostor": len(imp)}

    point = stats_of(np.arange(len(pid)))
    groups = list(pd.Series(np.arange(len(pid))).groupby(pid).indices.values()); n = len(groups)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, n, n)])
        boot.append(stats_of(idx))
    bdf = pd.DataFrame(boot); row = dict(point)
    for c in ("dprime", "eer", "tar_far0.01", "tar_far0.001"):
        row[f"{c}_ci_lo"], row[f"{c}_ci_hi"] = np.percentile(bdf[c], [2.5, 97.5])
    row.update(n_probe=len(pid), n_identities=n, n_boot=n_boot, n_impostor_per_probe=n_imp)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="tag:backbone:checkpoint")
    ap.add_argument("--cond-root", default="conditions")
    ap.add_argument("--gallery-split", default="gallery")
    ap.add_argument("--restorers", nargs="+", required=True)
    ap.add_argument("--out", default="results_factorial")
    ap.add_argument("--emb-cache", default="emb_cache_exact", help="embeddings per (tag, condition); reused across runs")
    ap.add_argument("--emb-dtype", default="float32", choices=["float32", "float16"],
                    help="precision of the cached embeddings. float32 (default) reproduces 04_eval_identification.py exactly; "
                         "float16 (used for the first revision round) halves the cache size but can change the rank of "
                         "near-tied probes")
    ap.add_argument("--identity-tags", nargs="*", default=[])
    ap.add_argument("--n-impostor", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out); (out / "per_probe").mkdir(parents=True, exist_ok=True)
    cache = Path(args.emb_cache); cache.mkdir(parents=True, exist_ok=True)
    dev = args.device; root = Path(args.cond_root)
    models = [m.split(":") for m in args.models]

    def cached(tag, cond):
        return cache / f"{tag}__{root.name}__{cond}.npy"

    def embed_condition(cond, need_tags):
        """Embed condition `cond` with every model in need_tags (skipping cached ones); returns manifest."""
        todo = [(t, b, c) for t, b, c in models if t in need_tags and not cached(t, cond).exists()]
        man = pd.read_csv(root / cond / "manifest.csv", dtype={"image_id": str, "identity": str})
        man = man[man.status == "ok"].reset_index(drop=True)
        if not todo:
            return man
        man2, arr = load_images(root / cond, args.workers); assert (man2.image_id.values == man.image_id.values).all()
        for t, b, c in todo:
            net = load_model(b, c, dev); t0 = time.time()
            np.save(cached(t, cond), embed_array(net, arr, dev).astype(args.emb_dtype))
            print(f"  embedded {cond} with {t} in {time.time()-t0:.0f}s", flush=True)
            del net; torch.cuda.empty_cache()
        del arr
        return man

    tags = [m[0] for m in models]
    mp_u = embed_condition("probe__none", tags)
    mg_u = embed_condition(f"{args.gallery_split}__none", tags)
    pid, gid = mp_u.identity.values, mg_u.identity.values
    has_det = "det_ok" in mp_u.columns and mp_u.det_ok.notna().all()
    gmask = (mg_u.det_ok.astype(int).values == 1) if has_det else None
    id_rows = []
    gs = args.gallery_split
    for R in args.restorers:
        mp_r = embed_condition(f"probe__{R}", tags); mg_r = embed_condition(f"{gs}__{R}", tags)
        assert (mp_r.image_id.values == mp_u.image_id.values).all() and (mg_r.image_id.values == mg_u.image_id.values).all()
        for tag, backbone, ckpt in models:
            E = {c: np.load(cached(tag, c)).astype(np.float32) for c in ("probe__none", f"probe__{R}", f"{gs}__none", f"{gs}__{R}")}
            combos = {"U/U": ("probe__none", f"{gs}__none"), "R/U": (f"probe__{R}", f"{gs}__none"),
                      "U/R": ("probe__none", f"{gs}__{R}"), "R/R": (f"probe__{R}", f"{gs}__{R}")}
            pp = pd.DataFrame({"probe_id": mp_u.image_id.values, "identity": pid})
            if has_det:
                pp["det_ok"] = mp_u.det_ok.astype(int).values
            for combo, (pc, gc) in combos.items():
                sims = sims_matrix(E[pc], E[gc], dev); rk = ranks_from_sims(sims, pid, gid)
                key = combo.replace("/", ""); pp[f"rank_{key}"] = rk
                row = {"tag": tag, "checkpoint": ckpt, "cond_root": args.cond_root, "restorer": R, "combo": combo, "subset": "all",
                       **rank_k(rk), "n_probe": len(pid), "n_gallery": len(gid)}
                append_results_row(out / "factorial.csv", row)
                if has_det:
                    dok = pp.det_ok.values == 1
                    for name, m in (("probe_det_ok", dok), ("probe_det_fail", ~dok)):
                        append_results_row(out / "factorial.csv", {**row, "subset": name, **rank_k(rk[m]), "n_probe": int(m.sum())})
                    rk_sub = ranks_from_sims(sims[dok], pid[dok], gid, gmask)
                    pp.loc[dok, f"rank_{key}_alignedsubset"] = rk_sub
                    append_results_row(out / "factorial.csv", {**row, "subset": "common_aligned", **rank_k(rk_sub),
                                                               "n_probe": int(dok.sum()), "n_gallery": int(gmask.sum())})
                if tag in args.identity_tags and (combo in ("R/U", "R/R") or (combo == "U/U" and R == args.restorers[0])):
                    st = identity_stats(sims, pid, gid, args.n_impostor, args.n_boot)
                    id_rows.append({"tag": tag, "restorer": "" if combo == "U/U" else R, "combo": combo, **st})
                    print(f"  identity {tag} {R} {combo}: d'={st['dprime']:.3f} EER={st['eer']:.1f} TAR@1%={st['tar_far0.01']:.1f}", flush=True)
                    pd.DataFrame(id_rows).to_csv(out / f"identity_{root.name}.csv", index=False)
                print(f"  {tag} {R} {combo}: Rank-1 {row['rank1']:.2f}", flush=True)
                del sims
            pp.to_csv(out / "per_probe" / f"{root.name}__{tag}__{R}.csv", index=False)
    write_run_meta(out / "meta" / f"{root.name}_{int(time.time())}", vars(args))


if __name__ == "__main__":
    main()
