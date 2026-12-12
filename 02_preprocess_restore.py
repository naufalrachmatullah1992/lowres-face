#!/usr/bin/env python
"""Step 2 — Fully specified preprocessing + restoration.

For every index file this script produces a *condition directory* of 112x112
RGB crops and a manifest that records, per image, exactly what happened:

    <out>/<condition>/<image_id>.png
    <out>/<condition>/manifest.csv   columns: image_id, identity, status,
                                     src_h, src_w, det_ok, det_fallback, restorer, note

Pipeline (sizes are logged so that Fig. "pipeline" in the paper can quote them):

    LR crop (h x w)
      └─ [optional] MTCNN detect+align (min_face_size configurable; failure → fallback policy)
      └─ resize → restorer input size (GFP-GAN/CodeFormer: 512x512, aligned mode, NO bg upsampler)
      └─ restorer (or none)
      └─ resize → 112x112 with --final-interp
      └─ save

Restorers: none (bicubic baseline), gfpgan, realesrgan, codeformer.
All restorers are frozen and deterministic, so each condition is built once and
reused by every seed/scenario.  After building two conditions, run
`--check-identical A B` to assert that both contain exactly the same image_ids.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common.io_utils import load_index, read_rgb, resize, write_rgb, write_run_meta


# ---------------------------------------------------------------- restorers
class NoRestorer:
    name = "none"
    in_size = None

    def __call__(self, img):
        return img


class GFPGANRestorer:
    """GFP-GAN in aligned mode: input must be 512x512; bg_upsampler disabled so
    that only the face restorer is evaluated."""
    name = "gfpgan"
    in_size = 512

    def __init__(self, weights: str, version: str = "1.4", weight: float = 0.5, device="cuda"):
        from gfpgan import GFPGANer
        arch = "clean" if version in ("1.2", "1.3", "1.4") else "original"
        self.g = GFPGANer(model_path=weights, upscale=1, arch=arch, channel_multiplier=2,
                          bg_upsampler=None, device=device)
        self.weight = weight
        self.name = f"gfpgan_v{version}_w{weight}"

    def __call__(self, img_rgb_512):
        import cv2
        bgr = cv2.cvtColor(img_rgb_512, cv2.COLOR_RGB2BGR)
        _, restored_faces, _ = self.g.enhance(bgr, has_aligned=True, only_center_face=True,
                                              paste_back=False, weight=self.weight)
        return cv2.cvtColor(restored_faces[0], cv2.COLOR_BGR2RGB)


class RealESRGANRestorer:
    """Generic blind SR baseline (x4), applied to the LR crop directly."""
    name = "realesrgan"
    in_size = None

    def __init__(self, weights: str, device="cuda"):
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        # pre_pad=0: TinyFace crops can be as narrow as 2 px, reflect-padding 10 px fails (logged in run_meta.json)
        self.u = RealESRGANer(scale=4, model_path=weights, model=model, tile=0, pre_pad=0, half=False, device=device)

    def __call__(self, img_rgb):
        import cv2
        out, _ = self.u.enhance(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), outscale=4)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


class CodeFormerRestorer:
    """Runs the official inference script per batch directory (aligned mode).
    Set CODEFORMER_ROOT to the cloned repository. Fidelity weight w is logged."""
    name = "codeformer"
    in_size = 512

    def __init__(self, w: float = 0.5, device="cuda"):
        self.root = Path(os.environ.get("CODEFORMER_ROOT", "CodeFormer"))
        assert (self.root / "inference_codeformer.py").exists(), "set CODEFORMER_ROOT"
        self.w = w
        self.name = f"codeformer_w{w}"

    def batch(self, in_dir: Path, out_dir: Path):
        cmd = ["python", str(self.root / "inference_codeformer.py"), "-w", str(self.w),
               "--has_aligned", "--input_path", str(in_dir), "--output_path", str(out_dir)]
        env = dict(os.environ, PYTHONPATH=str(self.root))
        subprocess.run(cmd, check=True, cwd=self.root, env=env, stdout=subprocess.DEVNULL)
        return out_dir / "restored_faces"


# ---------------------------------------------------------------- alignment
class Aligner:
    def __init__(self, min_face_size: int, device="cuda"):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(image_size=112, margin=0, min_face_size=min_face_size,
                           thresholds=[0.6, 0.7, 0.7], post_process=False, select_largest=True, device=device)

    def __call__(self, img_rgb):
        """Returns (aligned_112_rgb or None)."""
        from PIL import Image
        t = self.mtcnn(Image.fromarray(img_rgb))
        if t is None:
            return None
        return t.permute(1, 2, 0).numpy().astype(np.uint8)


def build_condition(df: pd.DataFrame, out_dir: Path, restorer, aligner, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    is_cf = isinstance(restorer, CodeFormerRestorer)
    tmp_root = out_dir.parent / "_tmp_codeformer" / out_dir.name if is_cf else None
    chunk, pending = [], []

    def flush():
        """CodeFormer batch mode: write pending 512x512 inputs, run once, collect outputs."""
        if not pending:
            return
        tmp_in, tmp_out = (tmp_root / "in").resolve(), (tmp_root / "out").resolve()
        shutil.rmtree(tmp_root, ignore_errors=True); tmp_in.mkdir(parents=True)
        for iid, img in pending:
            write_rgb(tmp_in / f"{iid}.png", img)
        res_dir = restorer.batch(tmp_in, tmp_out)
        for iid, _ in pending:
            img = read_rgb(res_dir / f"{iid}.png")
            write_rgb(out_dir / f"{iid}.png", resize(img, args.final_size, args.final_interp))
        pending.clear()
        shutil.rmtree(tmp_root, ignore_errors=True)

    for r in tqdm(df.itertuples(), total=len(df), desc=out_dir.name):
        if (out_dir / f"{r.image_id}.png").exists() and args.resume:
            rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=-1, src_w=-1,
                             det_ok=None, det_fallback="", restorer=restorer.name, note="resumed"))
            continue
        img = read_rgb(r.path)
        h, w = img.shape[:2]
        det_ok, fallback = None, ""
        if aligner is not None:
            al = aligner(img)
            if al is None:
                det_ok = 0
                fallback = args.fallback
                if args.fallback == "drop":
                    rows.append(dict(image_id=r.image_id, identity=r.identity, status="dropped",
                                     src_h=h, src_w=w, det_ok=0, det_fallback="drop", restorer=restorer.name, note=""))
                    continue
                # 'resize' fallback: use the original crop without alignment
            else:
                det_ok = 1
                img = al
        if restorer.in_size:
            img = resize(img, restorer.in_size, args.up_interp)
        if is_cf:
            pending.append((r.image_id, img))
            if len(pending) >= args.chunk:
                flush()
        else:
            img = restorer(img)
            img = resize(img, args.final_size, args.final_interp)
            write_rgb(out_dir / f"{r.image_id}.png", img)
        rows.append(dict(image_id=r.image_id, identity=r.identity, status="ok", src_h=h, src_w=w,
                         det_ok=det_ok, det_fallback=fallback, restorer=restorer.name, note=""))
    if is_cf:
        flush()

    man = pd.DataFrame(rows)
    man.to_csv(out_dir / "manifest.csv", index=False)
    n_fail = int((man.det_ok == 0).sum()) if aligner is not None else 0
    print(f"[{out_dir.name}] images={len(man)} ok={int((man.status=='ok').sum())} "
          f"detection_failures={n_fail} ({100*n_fail/max(len(man),1):.2f}%)")
    return man


def check_identical(a: Path, b: Path):
    ma = pd.read_csv(a / "manifest.csv", dtype={"image_id": str, "identity": str}); mb = pd.read_csv(b / "manifest.csv", dtype={"image_id": str, "identity": str})
    sa = set(ma[ma.status == "ok"].image_id); sb = set(mb[mb.status == "ok"].image_id)
    print(f"{a.name}: {len(sa)}  {b.name}: {len(sb)}  common: {len(sa & sb)}")
    assert sa == sb, f"conditions differ: only in A={len(sa - sb)}, only in B={len(sb - sa)}"
    print("OK: both conditions contain exactly the same image set.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", nargs="*", default=[], help="index csv files (train/val/probe/gallery)")
    ap.add_argument("--out", default="conditions")
    ap.add_argument("--restorer", default="none", choices=["none", "gfpgan", "realesrgan", "codeformer"])
    ap.add_argument("--weights", default="", help="restorer checkpoint")
    ap.add_argument("--gfpgan-version", default="1.4")
    ap.add_argument("--fidelity-weight", type=float, default=0.5, help="GFP-GAN weight / CodeFormer w")
    ap.add_argument("--align", action="store_true", help="run MTCNN alignment before restoration")
    ap.add_argument("--min-face-size", type=int, default=12, help="MTCNN min_face_size (default 20 fails on 20x16 inputs)")
    ap.add_argument("--fallback", default="resize", choices=["resize", "drop"], help="policy when detection fails")
    ap.add_argument("--up-interp", default="bicubic", help="interpolation LR → restorer input")
    ap.add_argument("--final-interp", default="bicubic", help="interpolation restorer output → 112x112")
    ap.add_argument("--final-size", type=int, default=112)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=2000, help="images per CodeFormer subprocess call")
    ap.add_argument("--resume", action="store_true", help="skip images whose output already exists")
    ap.add_argument("--check-identical", nargs=2, metavar=("DIR_A", "DIR_B"))
    args = ap.parse_args()

    if args.check_identical:
        check_identical(Path(args.check_identical[0]), Path(args.check_identical[1]))
        return

    if args.restorer == "none":
        restorer = NoRestorer()
    elif args.restorer == "gfpgan":
        restorer = GFPGANRestorer(args.weights, args.gfpgan_version, args.fidelity_weight, args.device)
    elif args.restorer == "realesrgan":
        restorer = RealESRGANRestorer(args.weights, args.device)
    else:
        restorer = CodeFormerRestorer(args.fidelity_weight, args.device)
    aligner = Aligner(args.min_face_size, args.device) if args.align else None

    for idx in args.index:
        df = load_index(idx)
        cond = f"{Path(idx).stem}__{restorer.name}"
        out_dir = Path(args.out) / cond
        build_condition(df, out_dir, restorer, aligner, args)
        write_run_meta(out_dir, vars(args), {"restorer_name": restorer.name, "restorer_in_size": restorer.in_size})


if __name__ == "__main__":
    main()
