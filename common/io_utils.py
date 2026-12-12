"""Shared helpers: seeding, image I/O, index files, run metadata.

Every script writes a `run_meta.json` (config, seed, git hash, library
versions) next to its outputs so that every run can be reproduced.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# Interpolation names used in configs → OpenCV flags.  The name chosen must be
# reported in the paper.
INTERP = {
    "bicubic": cv2.INTER_CUBIC,
    "bilinear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "nearest": cv2.INTER_NEAREST,
    "lanczos": cv2.INTER_LANCZOS4,
}


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def resize(img: np.ndarray, size: int | tuple[int, int], interp: str = "bicubic") -> np.ndarray:
    if isinstance(size, int):
        size = (size, size)
    return cv2.resize(img, size, interpolation=INTERP[interp])


def to_tensor_arcface(img_rgb_112: np.ndarray) -> torch.Tensor:
    """insightface normalisation: (x - 127.5) / 127.5, CHW float32."""
    t = torch.from_numpy(img_rgb_112).permute(2, 0, 1).float()
    return (t - 127.5) / 127.5


def git_hash() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_meta(out_dir: str | Path, config: dict, extra: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "config": config,
        "argv": sys.argv,
        "git_hash": git_hash(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if extra:
        meta.update(extra)
    with open(out_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)


def load_index(csv_path: str | Path) -> pd.DataFrame:
    """Index files have at least columns: image_id, path, identity."""
    df = pd.read_csv(csv_path, dtype={"image_id": str, "identity": str})
    for c in ("image_id", "path", "identity"):
        if c not in df.columns:
            raise ValueError(f"{csv_path} must contain column '{c}'")
    return df


def append_results_row(results_csv: str | Path, row: dict) -> None:
    """Single source of truth for every number in the paper."""
    results_csv = Path(results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if results_csv.exists():   # align columns so that new fields never break the CSV
        df = pd.concat([pd.read_csv(results_csv), df], ignore_index=True)
    df.to_csv(results_csv, index=False)
