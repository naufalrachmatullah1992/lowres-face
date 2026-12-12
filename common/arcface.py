"""ArcFace additive angular margin head and embedding extraction utilities."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class ArcMarginProduct(nn.Module):
    """cos(theta + m) logits, as in Deng et al. (CVPR 2019). s and m are config
    values that must be reported."""

    def __init__(self, in_features: int, n_classes: int, s: float = 64.0, m: float = 0.5, easy_margin: bool = False):
        super().__init__()
        self.s, self.m = s, m
        self.weight = nn.Parameter(torch.empty(n_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.easy_margin = easy_margin
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt(1.0 - cosine ** 2)
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine).scatter_(1, label.view(-1, 1), 1.0)
        return self.s * (one_hot * phi + (1.0 - one_hot) * cosine)


@torch.no_grad()
def extract_embeddings(model: nn.Module, loader, device: str = "cuda", flip_tta: bool = False) -> np.ndarray:
    """Returns L2-normalised embeddings in loader order."""
    model.eval()
    out = []
    for x in loader:
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.to(device, non_blocking=True)
        e = model(x)
        if isinstance(e, (tuple, list)):   # AdaFace backbone returns (embedding, norm)
            e = e[0]
        if flip_tta:
            e = e + model(torch.flip(x, dims=[3]))
        out.append(F.normalize(e).cpu())
    return torch.cat(out).numpy()


def cosine_matrix(a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """a: (n,d), b: (m,d), both normalised → (n,m) cosine similarities."""
    a_t = torch.from_numpy(a)
    b_t = torch.from_numpy(b).T
    sims = []
    for i in range(0, len(a_t), chunk):
        sims.append((a_t[i:i + chunk] @ b_t).numpy())
    return np.concatenate(sims, 0)


def rank_of_true_identity(sims: np.ndarray, probe_ids: np.ndarray, gallery_ids: np.ndarray) -> np.ndarray:
    """For each probe, 1-based rank of the best-scoring gallery entry with the
    correct identity (standard closed-set CMC definition)."""
    ranks = np.full(len(probe_ids), np.iinfo(np.int32).max, dtype=np.int64)
    order = np.argsort(-sims, axis=1)
    for i in range(len(probe_ids)):
        hits = np.nonzero(gallery_ids[order[i]] == probe_ids[i])[0]
        if len(hits):
            ranks[i] = hits[0] + 1
    return ranks
