#!/usr/bin/env python
"""Step 1 — Build and document the data partitions.

Produces identity-disjoint index files for the standard QMUL-TinyFace protocol:

    splits/train.csv      fine-tuning images (training identities minus validation)
    splits/val.csv        identity-disjoint validation identities (model selection ONLY)
    splits/probe.csv      standard probe set
    splits/gallery.csv    gallery_match + distractors (column is_distractor)
    splits/summary.json   sample / identity counts per partition  → Table "partition"

Expected TinyFace layout (as released):
    <root>/Training_Set/<identity>/<image>.jpg
    <root>/Testing_Set/Probe/<identity>_<k>.jpg
    <root>/Testing_Set/Gallery_Match/<identity>_<k>.jpg
    <root>/Testing_Set/Gallery_Distractor/<anything>.jpg
If your copy uses a different naming, adjust `--id-regex`.

The test partition is never used for selection; the validation split is carved
out of the training identities with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common.io_utils import list_images, write_run_meta


def index_dir(root: Path, id_from: str, id_regex: str) -> pd.DataFrame:
    rows = []
    for p in list_images(root):
        if id_from == "parent":
            ident = p.parent.name
        else:
            m = re.match(id_regex, p.stem)
            if not m:
                raise ValueError(f"cannot parse identity from {p.name} with regex {id_regex}")
            ident = m.group(1)
        rows.append({"image_id": p.stem, "path": str(p), "identity": ident})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="TinyFace root directory")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--val-frac", type=float, default=0.10, help="fraction of TRAINING identities held out for validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--id-regex", default=r"^(\d+)_", help="regex with one group capturing identity from file stem (test set)")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_all = index_dir(root / "Training_Set", "parent", args.id_regex)
    probe = index_dir(root / "Testing_Set" / "Probe", "regex", args.id_regex)
    g_match = index_dir(root / "Testing_Set" / "Gallery_Match", "regex", args.id_regex)
    g_dis = index_dir(root / "Testing_Set" / "Gallery_Distractor", "parent", args.id_regex)
    g_dis["identity"] = ["distractor_" + s for s in g_dis["image_id"]]
    g_match["is_distractor"], g_dis["is_distractor"] = 0, 1
    gallery = pd.concat([g_match, g_dis], ignore_index=True)

    # identity-disjoint validation split
    rng = np.random.default_rng(args.seed)
    ids = np.array(sorted(train_all["identity"].unique()))
    rng.shuffle(ids)
    n_val = int(round(len(ids) * args.val_frac))
    val_ids = set(ids[:n_val])
    val = train_all[train_all["identity"].isin(val_ids)].reset_index(drop=True)
    train = train_all[~train_all["identity"].isin(val_ids)].reset_index(drop=True)

    # consistency with the official protocol files: the .mat files re-index identities
    # (1..2569); the file-name identity must map one-to-one onto the official id.
    try:
        from scipy.io import loadmat
        fname2mat = {}
        for name, df, mat, kimg, kid in (("probe", probe, root / "Testing_Set" / "probe_img_ID_pairs.mat", "probe_set", "probe_ids"),
                                         ("gallery_match", g_match, root / "Testing_Set" / "gallery_match_img_ID_pairs.mat", "gallery_set", "gallery_ids")):
            if not mat.exists():
                continue
            m = loadmat(mat)
            off = {str(a[0]).replace(".jpg", ""): int(i) for a, i in zip(m[kimg].ravel(), m[kid].ravel())}
            assert set(off) == set(df.image_id), f"{name}: file list differs from official .mat ({len(df)} files vs {len(off)} entries)"
            for r in df.itertuples():
                prev = fname2mat.setdefault(r.identity, off[r.image_id])
                assert prev == off[r.image_id], f"{name}: identity {r.identity} maps to several official ids ({prev}, {off[r.image_id]})"
            print(f"[{name}] {len(off)} images verified against {mat.name}")
        inv = {}
        for k, v in fname2mat.items():
            assert inv.setdefault(v, k) == k, f"official id {v} maps to several file-name identities"
        print(f"file-name identity ↔ official id mapping is one-to-one ({len(fname2mat)} identities)")
    except ImportError:
        print("scipy not available: skipped .mat verification")

    # leakage checks
    test_ids = set(probe["identity"]) | set(g_match["identity"])
    assert not (set(train_all["identity"]) & test_ids), "training identities overlap with test identities!"
    assert not (set(train["identity"]) & set(val["identity"])), "train/val identities overlap!"
    assert set(probe["identity"]) <= set(g_match["identity"]), "some probe identities have no gallery match"

    for name, df in [("train", train), ("val", val), ("probe", probe), ("gallery", gallery)]:
        df.to_csv(out / f"{name}.csv", index=False)

    summary = {
        "train_images": len(train), "train_identities": train["identity"].nunique(),
        "val_images": len(val), "val_identities": val["identity"].nunique(),
        "probe_images": len(probe), "probe_identities": probe["identity"].nunique(),
        "gallery_match_images": int((gallery.is_distractor == 0).sum()),
        "gallery_match_identities": g_match["identity"].nunique(),
        "gallery_distractor_images": int((gallery.is_distractor == 1).sum()),
        "val_frac": args.val_frac, "seed": args.seed,
        "note": "Accuracies must be multiples of 100/probe_images; verify reported values against this.",
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    write_run_meta(out, vars(args))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
