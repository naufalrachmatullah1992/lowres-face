#!/usr/bin/env python
"""Revision round 1 figures: CMC and multi-resolution panels without in-figure letters (IJIES format), panel titles name
the plotted quantity, legends placed outside the axes."""
from __future__ import annotations
import glob, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common.figstyle import DOUBLE, INK, INK2, STYLE, entity_color, save, use_style
import importlib
F = importlib.import_module("10_make_figures")
use_style()
out = Path("figures_rev"); out.mkdir(exist_ok=True)

# ---- CMC
res = pd.read_csv("results/results.csv")
cmc = {}
for f in glob.glob("results/cmc/*.npy"):
    m = re.match(r"(.+)_seed(\d+)_(restored|unrestored)\.npy", Path(f).name)
    if m: cmc.setdefault((m.group(1), m.group(3)), []).append(np.load(f))
scen_lr = {s: l for s, l in res.drop_duplicates("scenario").set_index("scenario")["lr"].to_dict().items()
           if pd.notna(l) and not any(t in s for t in ("codeformer", "realesrgan"))}
scen_train = res.drop_duplicates("scenario").set_index("scenario")["train_input"].to_dict()
lrs = sorted(set(scen_lr.values()), reverse=True)
fig, axes = plt.subplots(1, len(lrs), figsize=(DOUBLE, 6.2 * 0.3937), sharey=True)
for ax, lr in zip(axes, lrs):
    for sc in sorted(s for s, l in scen_lr.items() if l == lr):
        for cond in ("unrestored", "restored"):
            arr = np.array(cmc.get((sc, cond), []))
            if not len(arr): continue
            x = np.arange(1, arr.shape[1] + 1); col = entity_color("gfpgan") if scen_train[sc] == "restored" else INK2
            ax.plot(x, arr.mean(0), color=col, ls=STYLE[cond]["ls"])
            if len(arr) > 1: ax.fill_between(x, arr.min(0), arr.max(0), color=col, alpha=0.15, lw=0)
    ax.set_title("Scenario 7 (standard)" if abs(lr - 0.01) < 1e-9 else f"Learning rate {lr:g}", fontsize=8)
    ax.set_xlabel("Rank K"); ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 20, 50]); ax.set_xticklabels([1, 5, 10, 20, 50])
axes[0].set_ylabel("Identification accuracy (%)")
handles = [Line2D([], [], color=INK2, ls="--", label="fine-tuned on unrestored, unrestored test images"),
           Line2D([], [], color=INK2, ls="-", label="fine-tuned on unrestored, GFP-GAN-restored test images"),
           Line2D([], [], color=entity_color("gfpgan"), ls="--", label="fine-tuned on restored, unrestored test images"),
           Line2D([], [], color=entity_color("gfpgan"), ls="-", label="fine-tuned on restored, GFP-GAN-restored test images")]
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.22), frameon=False)
save(fig, out, "fig_cmc")

# ---- multi-resolution
d = pd.read_csv("results_synth2/synth_summary.csv"); d["rec"] = d["rec"].fillna("")
panels = [("rank1", "arcface", "Rank-1 accuracy (%), ArcFace"), ("rank1", "adaface", "Rank-1 accuracy (%), AdaFace"),
          ("ids", "arcface", "Identity similarity to ground truth, ArcFace"), ("ids", "adaface", "Identity similarity to ground truth, AdaFace"),
          ("lpips", "", "LPIPS to ground truth (lower is better)"), ("musiq", "", "MUSIQ (higher is better)")]
fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 2 * 5.2 * 0.3937)); axes = axes.ravel()
for ax, (m, rc, title) in zip(axes, panels):
    for r, g in d[(d.metric == m) & (d.rec == rc)].groupby("restorer"):
        g = g.sort_values("size_px")
        ax.errorbar(g.size_px, g["mean"], yerr=g.get("std"), color=entity_color(r), marker="o", ms=3, capsize=1.5, lw=1.1, label=F.method_name(r))
    ax.set_xscale("log", base=2); ax.set_xticks(sorted(d.size_px.unique())); ax.set_xticklabels(sorted(d.size_px.unique()))
    ax.set_xlabel("Face size (px, shortest side)"); ax.set_title(title, fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.06), frameon=False)
fig.tight_layout(w_pad=1.5)
save(fig, out, "fig_resolution")
print(sorted(p.name for p in out.glob("*.png")))
