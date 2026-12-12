#!/usr/bin/env python
"""Step 2b — Landmark-based alignment + restoration.

For every image: upsample the crop ×UP (bicubic), detect 5 landmarks with MTCNN, then
    none        : similarity-warp crop → ArcFace 112×112 template
    realesrgan  : Real-ESRGAN ×4 on the raw crop → warp (landmarks in ×4 coordinates) → ArcFace 112 template
    gfpgan/codeformer : warp → FFHQ 512 template (the restorers' own aligned-mode template) → restore →
                        fixed similarity transform FFHQ-template → ArcFace-template (112)
Detection failure → fallback: the step-2 path (plain resize), recorded in manifest (det_ok = 0).

Outputs <out>/<split>__<restorer>/ with manifest.csv (image_id, identity, status, src_h, src_w, det_ok, det_fallback, restorer, note)
plus landmarks.csv (cached per split, reused by every restorer) so that all conditions share identical landmarks.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.transform import SimilarityTransform
from tqdm import tqdm

from common.io_utils import load_index, read_rgb, resize, write_rgb, write_run_meta

ARC112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
FFHQ512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)


def warp(img, src_pts, dst_pts, size):
    t = SimilarityTransform(); t.estimate(np.asarray(src_pts, np.float32), np.asarray(dst_pts, np.float32))
    return cv2.warpAffine(img, t.params[:2].astype(np.float32), (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


FFHQ2ARC = SimilarityTransform(); FFHQ2ARC.estimate(FFHQ512, ARC112)


def ffhq_to_arc(img512):
    return cv2.warpAffine(img512, FFHQ2ARC.params[:2].astype(np.float32), (112, 112), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


class Landmarker:
    def __init__(self, up: int, min_face: int, device="cuda"):
        from facenet_pytorch import MTCNN
        self.up = up
        self.m = MTCNN(keep_all=True, min_face_size=min_face, thresholds=[0.6, 0.7, 0.7], device=device, select_largest=True)

    def __call__(self, img):
        """returns 5x2 landmarks in ×up coordinates, or None"""
        from PIL import Image
        big = resize(img, (img.shape[0] * self.up, img.shape[1] * self.up), "bicubic") if self.up != 1 else img
        try:
            boxes, probs, pts = self.m.detect(Image.fromarray(big), landmarks=True)
        except RuntimeError:          # MTCNN scale pyramid empty for tiny crops (e.g. 2-px-wide distractors)
            return None, big
        if boxes is None or len(boxes) == 0:
            return None, big
        boxes = np.asarray(boxes, dtype=np.float32); pts = np.asarray(pts, dtype=np.float32)
        # prefer the box closest to the image centre among the two largest (crops are face-centred)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]); order = np.argsort(-area)[:2]
        c = np.array([big.shape[1] / 2, big.shape[0] / 2]); cen = np.stack([(boxes[order, 0] + boxes[order, 2]) / 2, (boxes[order, 1] + boxes[order, 3]) / 2], 1)
        k = order[np.argmin(np.linalg.norm(cen - c, axis=1))]
        return pts[k].astype(np.float32), big


def load_or_make_landmarks(df, cache: Path, lm: Landmarker):
    if cache.exists():
        d = pd.read_csv(cache, dtype={"image_id": str}); d = d.set_index("image_id")
        if set(df.image_id) <= set(d.index):
            return d
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc=f"landmarks {cache.parent.name}"):
        img = read_rgb(r.path); pts, _ = lm(img)
        rows.append(dict(image_id=r.image_id, det_ok=int(pts is not None), src_h=img.shape[0], src_w=img.shape[1],
                         **({f"p{i}{a}": float(pts[i][j]) for i in range(5) for j, a in enumerate("xy")} if pts is not None else {})))
    d = pd.DataFrame(rows); cache.parent.mkdir(parents=True, exist_ok=True); d.to_csv(cache, index=False)
    return d.set_index("image_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--out", default="conditions_aligned")
    ap.add_argument("--restorer", default="none", choices=["none", "gfpgan", "realesrgan", "codeformer"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--gfpgan-version", default="1.4")
    ap.add_argument("--fidelity-weight", type=float, default=0.5)
    ap.add_argument("--up", type=int, default=4, help="bicubic upsampling factor before MTCNN")
    ap.add_argument("--min-face-size", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import importlib
    s2 = importlib.import_module("02_preprocess_restore")
    if args.restorer == "none":
        restorer = s2.NoRestorer()
    elif args.restorer == "gfpgan":
        restorer = s2.GFPGANRestorer(args.weights, args.gfpgan_version, args.fidelity_weight, args.device)
    elif args.restorer == "realesrgan":
        restorer = s2.RealESRGANRestorer(args.weights, args.device)
    else:
        restorer = s2.CodeFormerRestorer(args.fidelity_weight, args.device)
    is_cf = args.restorer == "codeformer"
    lm = Landmarker(args.up, args.min_face_size, args.device)

    for idx in args.index:
        df = load_index(idx); split = Path(idx).stem
        out_dir = Path(args.out) / f"{split}__{restorer.name}"; out_dir.mkdir(parents=True, exist_ok=True)
        lmk = load_or_make_landmarks(df, Path(args.out) / "_landmarks" / f"{split}.csv", lm)
        rows, pending = [], []
        tmp_root = Path(args.out) / "_tmp_codeformer" / out_dir.name

        def flush():
            if not pending:
                return
            import shutil
            tmp_in, tmp_out = (tmp_root / "in").resolve(), (tmp_root / "out").resolve()
            shutil.rmtree(tmp_root, ignore_errors=True); tmp_in.mkdir(parents=True)
            for iid, img512, _ in pending:
                write_rgb(tmp_in / f"{iid}.png", img512)
            res = restorer.batch(tmp_in, tmp_out)
            for iid, _, aligned in pending:
                o = read_rgb(res / f"{iid}.png")
                write_rgb(out_dir / f"{iid}.png", ffhq_to_arc(o) if aligned else resize(o, 112, "bicubic"))
            pending.clear(); shutil.rmtree(tmp_root, ignore_errors=True)

        for r in tqdm(df.itertuples(), total=len(df), desc=out_dir.name):
            dst = out_dir / f"{r.image_id}.png"
            L = lmk.loc[r.image_id]
            ok = int(L.det_ok) == 1
            if args.resume and dst.exists():
                rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=int(L.src_h), src_w=int(L.src_w), det_ok=int(ok), det_fallback="" if ok else "resize", restorer=restorer.name, note="resumed")); continue
            img = read_rgb(r.path)
            pts = np.array([[L[f"p{i}x"], L[f"p{i}y"]] for i in range(5)], np.float32) if ok else None
            big = resize(img, (img.shape[0] * args.up, img.shape[1] * args.up), "bicubic")
            if args.restorer == "none":
                outimg = warp(big, pts, ARC112, 112) if ok else resize(img, 112, "bicubic")
            elif args.restorer == "realesrgan":
                sr = restorer(img)                                   # ×4 → same coordinates as `big`
                outimg = warp(sr, pts, ARC112, 112) if ok else resize(sr, 112, "bicubic")
            else:                                                     # gfpgan / codeformer, FFHQ template
                img512 = warp(big, pts, FFHQ512, 512) if ok else resize(img, 512, "bicubic")
                if is_cf:
                    pending.append((r.image_id, img512, ok))
                    if len(pending) >= args.chunk:
                        flush()
                    rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=int(L.src_h), src_w=int(L.src_w), det_ok=int(ok), det_fallback="" if ok else "resize", restorer=restorer.name, note=""))
                    continue
                o = restorer(img512)
                outimg = ffhq_to_arc(o) if ok else resize(o, 112, "bicubic")
            write_rgb(dst, outimg)
            rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=int(L.src_h), src_w=int(L.src_w), det_ok=int(ok), det_fallback="" if ok else "resize", restorer=restorer.name, note=""))
        if is_cf:
            flush()
        man = pd.DataFrame(rows); man.to_csv(out_dir / "manifest.csv", index=False)
        nf = int((man.det_ok == 0).sum())
        print(f"[{out_dir.name}] images={len(man)} detection_failures={nf} ({100*nf/max(len(man),1):.2f}%)")
        write_run_meta(out_dir, vars(args), {"restorer_name": restorer.name, "arcface_template": ARC112.tolist(), "ffhq_template": FFHQ512.tolist()})


if __name__ == "__main__":
    main()
