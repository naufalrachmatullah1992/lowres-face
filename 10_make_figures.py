#!/usr/bin/env python
"""Step 10 — Publication figures generated from pipeline outputs (never from
hand-typed numbers).  Each figure is skipped gracefully if its inputs are absent.

    python 10_make_figures.py --results results --runs runs --synth-summary results/synth_summary.csv \
        --conditions conditions --out figures

Figures (vector PDF + 300-dpi PNG, journal column widths, CVD-safe palette):
  fig_cmc              CMC curves (ranks 1–50) with seed bands, restored vs unrestored, one panel per LR
  fig_gains_forest     ΔRank-K (restored − unrestored) with 95% CI across seeds + per-probe bootstrap CI
  fig_restorers        Head-to-head restorers: unrestored→restored dumbbells of Rank-1 (mean ± std)
  fig_training         Validation Rank-1 per epoch, one hue light→dark for LR, thin lines per seed
  fig_identity         Genuine/impostor score densities before vs after restoration, d′/EER annotated
  fig_flips            Per-probe outcome transitions (both correct / fixed / broken / both wrong)
  fig_iqa_vs_identity  ΔIQA vs Δgenuine-score scatter with Spearman ρ, one panel per IQA metric
  fig_resolution       Resolution → recognition / identity curves from the synthetic experiment
  fig_qualitative      Image grid: LR | bicubic | each restorer | GT for success and failure cases
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common.figstyle import DOUBLE, SINGLE, GRID, INK, INK2, LR_SHADES, MUTED, STYLE, entity_color, panel_label, pretty, save, use_style

use_style()


# ----------------------------------------------------------------- helpers
def method_name(name) -> str:
    """Method name only, without version / fidelity-weight tags.
    gfpgan_v1.4_w0.5 -> GFP-GAN ; codeformer_w0.5 -> CodeFormer ; realesrgan -> Real-ESRGAN"""
    key = str(name).lower()
    table = {"gfpgan": "GFP-GAN", "codeformer": "CodeFormer", "realesrgan": "Real-ESRGAN",
             "none": "Unrestored (bicubic)", "unrestored": "Unrestored", "restored": "Restored",
             "lr": "LR input", "gt": "Ground truth"}
    for k, v in table.items():
        if key.startswith(k):
            return v
    return pretty(name).split(" ")[0]


def scenario_label(s):
    """S3_lr0.006_codeformer_w0.5 -> Scenario 3 (LR 0.006), CodeFormer"""
    m = re.match(r"S(\d)_(?:lr([0-9.]+)|std)(?:_(.+))?$", str(s))
    if not m:
        return str(s)
    lr_txt = ("LR " + m.group(2)) if m.group(2) else "standard pipeline"
    base = "Scenario %s (%s)" % (m.group(1), lr_txt)
    if m.group(3):
        base += ", " + method_name(m.group(3))
    return base


def lr_shade(lr, lrs):
    lrs = sorted(lrs, reverse=True)  # largest LR = lightest
    return LR_SHADES[min(lrs.index(lr), len(LR_SHADES) - 1)]


def ci95(a):
    a = np.asarray(a, float)
    if len(a) < 2:
        return np.nan, np.nan
    return stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=stats.sem(a))


# ----------------------------------------------------------------- fig_cmc
def fig_cmc(results_dir: Path, out: Path):
    res = pd.read_csv(results_dir / "results.csv")
    files = glob.glob(str(results_dir / "cmc" / "*.npy"))
    if not files:
        return
    cmc = {}
    for f in files:
        m = re.match(r"(.+)_seed(\d+)_(restored|unrestored)\.npy", Path(f).name)
        if m:
            cmc.setdefault((m.group(1), m.group(3)), []).append(np.load(f))
    scen_lr = {s: l for s, l in res.drop_duplicates("scenario").set_index("scenario")["lr"].to_dict().items()
               if pd.notna(l) and not any(t in s for t in ("codeformer", "realesrgan"))}   # fine-tuned, GFP-GAN pairs only
    scen_train = res.drop_duplicates("scenario").set_index("scenario")["train_input"].to_dict()
    lrs = sorted(set(scen_lr.values()), reverse=True)
    fig, axes = plt.subplots(1, len(lrs), figsize=(DOUBLE, 6 * 0.3937), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, lr in zip(axes, lrs):
        for sc in sorted(s for s, l in scen_lr.items() if l == lr):
            for cond in ("unrestored", "restored"):
                arr = np.array(cmc.get((sc, cond), []))
                if not len(arr):
                    continue
                x = np.arange(1, arr.shape[1] + 1)
                mean = arr.mean(0)
                col = entity_color("gfpgan") if scen_train[sc] == "restored" else INK2
                ax.plot(x, mean, color=col, **{k: v for k, v in STYLE[cond].items() if k == "ls"},
                        label=f"{sc} ({scen_train[sc]} train), {cond} test")
                if len(arr) > 1:
                    lo, hi = arr.min(0), arr.max(0)
                    ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_title("scenario 7 (std. pipeline)" if abs(lr - 0.01) < 1e-9 else f"learning rate = {lr:g}")
        ax.set_xlabel("Rank K")
        ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 20, 50]); ax.set_xticklabels([1, 5, 10, 20, 50])
    axes[0].set_ylabel("Identification accuracy (%)")
    handles = [Line2D([], [], color=INK2, ls="-", label="colour: fine-tuned on unrestored"), Line2D([], [], color=entity_color("gfpgan"), ls="-", label="colour: fine-tuned on restored"),
               Line2D([], [], color=INK2, ls="--", label="line: unrestored test images"), Line2D([], [], color=INK2, ls="-", label="line: restored test images")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.25), frameon=False)
    for ax, l in zip(axes, "abcd"):
        ax.text(0.5, -0.27, l, transform=ax.transAxes, ha="center", va="top", fontsize=9, fontweight="bold", color=INK, clip_on=False)
    # fig.text(0.5, -0.30, "Bands: min–max over seeds; lines: mean; logarithmic rank axis.", ha="center", fontsize=7, color=MUTED)
    save(fig, out, "fig_cmc")


# ----------------------------------------------------------------- fig_gains_forest
def fig_gains_forest(results_dir: Path, out: Path):
    f_seed = results_dir / "stats" / "across_seeds.csv"
    f_pp = results_dir / "stats" / "per_probe_mcnemar_bootstrap.csv"
    if not f_seed.exists():
        return
    st = pd.read_csv(f_seed)
    pp = pd.read_csv(f_pp) if f_pp.exists() else None
    ranks = sorted(st["rank"].unique())
    fig, axes = plt.subplots(1, len(ranks), figsize=(DOUBLE, 5.5 * 0.3937), sharey=True)
    axes = np.atleast_1d(axes)
    scen = sorted(st.scenario.unique())
    y = np.arange(len(scen))[::-1]
    for ax, k in zip(axes, ranks):
        s = st[st["rank"] == k].set_index("scenario").reindex(scen)
        ax.axvline(0, color=INK2, lw=0.6)
        # per-probe bootstrap CI (thin, behind) averaged over seeds
        if pp is not None:
            p = pp[pp["rank"] == k].groupby("scenario")[["ci_lo", "ci_hi"]].mean().reindex(scen)
            ax.hlines(y, p.ci_lo, p.ci_hi, color=GRID, lw=4, zorder=1)
        stable = s.stable.fillna(False).astype(bool).values
        ax.hlines(y, s.ci_lo, s.ci_hi, color=INK, lw=1.0, zorder=2)
        ax.scatter(s.delta_mean[stable], y[stable], s=22, color=entity_color("gfpgan"), zorder=3, label="stable (95% CI excludes 0)")
        ax.scatter(s.delta_mean[~stable], y[~stable], s=22, facecolor="white", edgecolor=entity_color("gfpgan"), zorder=3,
                   label="within seed variability")
        lo, hi = ax.get_xlim(); pad = (hi - lo) * 0.35
        ax.set_xlim(lo, hi + pad)
        for yi, v in zip(y, s.delta_mean):
            ax.text(hi + pad * 0.95, yi, f"{v:+.2f}", va="center", ha="right", fontsize=7, color=INK2)
        ax.set_title(f"ΔRank-{k} (pp)")
        ax.set_yticks(y); ax.set_yticklabels([scenario_label(s) for s in scen])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    # fig.text(0.5, -0.19, "Black: 95% CI across seeds. Grey band: per-probe paired-bootstrap 95% CI (mean over seeds).",
    #          ha="center", fontsize=7, color=MUTED)
    for ax, l in zip(axes, "abcd"):
            ax.text(0.5, -0.20, l, transform=ax.transAxes, ha="center", va="top", fontsize=9, fontweight="bold", color=INK, clip_on=False)
    save(fig, out, "fig_gains_forest")


# ----------------------------------------------------------------- fig_restorers
def fig_restorers(results_dir: Path, out: Path, rank="rank1", lr: float | None = None):
    """Head-to-head at ONE learning rate (default: the LR of the best restored-test
    configuration), so that optimisation effects are not mixed into the comparison."""
    res = pd.read_csv(results_dir / "results.csv")
    if res.restorer.nunique() < 2 and res.test_input.nunique() < 2:
        return
    if lr is None and "lr" in res.columns and res.lr.notna().any():
        lr = res[res.test_input == "restored"].groupby("lr")[rank].mean().idxmax()
    if lr is not None:
        res = res[np.isclose(res.lr, lr)]
    g = res.groupby(["restorer", "train_input", "test_input"])[rank].agg(["mean", "std"]).reset_index()
    restorers = sorted(g.restorer.unique(), key=lambda r: list(entity_color(x) for x in [r]))
    fig, ax = plt.subplots(figsize=(SINGLE, 5.5 * 0.3937))
    y = 0
    ticks, labels = [], []
    for r in restorers:
        for tin in ("unrestored", "restored"):
            sub = g[(g.restorer == r) & (g.train_input == tin)].set_index("test_input")
            if "unrestored" not in sub.index or "restored" not in sub.index:
                continue
            a, b = sub.loc["unrestored"], sub.loc["restored"]
            ax.plot([a["mean"], b["mean"]], [y, y], color=entity_color(r), lw=1.2, zorder=1)
            ax.errorbar(a["mean"], y, xerr=a["std"], fmt="o", color=INK2, ms=4, capsize=1.5, lw=0.6, zorder=2)
            ax.errorbar(b["mean"], y, xerr=b["std"], fmt="s", color=entity_color(r), ms=4, capsize=1.5, lw=0.6, zorder=2)
            ax.text(max(a["mean"] + a["std"], b["mean"] + b["std"]) + 0.25, y, f"{b['mean'] - a['mean']:+.2f}",
                    va="center", ha="left", fontsize=7, color=INK2)
            ticks.append(y); labels.append(f"{method_name(r)}\ntrain: {tin}")
            y -= 1
    ax.set_yticks(ticks); ax.set_yticklabels(labels)
    lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + (hi - lo) * 0.18)
    ax.set_xlabel(f"{rank.replace('rank', 'Rank-')} accuracy (%)" + (f"  —  learning rate {lr:g}" if lr is not None else ""))
    ax.legend(handles=[Line2D([], [], marker="o", color=INK2, ls="", label="unrestored test input"),
                       Line2D([], [], marker="s", color=INK, ls="", label="restored test input")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, "fig_restorers")


# ----------------------------------------------------------------- fig_training
def fig_training(runs_dir: Path, out: Path):
    logs = glob.glob(str(runs_dir / "*" / "seed*" / "log.csv"))
    if not logs:
        return
    rows = []
    for f in logs:
        p = Path(f)
        df = pd.read_csv(f); df["scenario"] = p.parent.parent.name; df["seed"] = p.parent.name
        m = re.search(r"lr([0-9.]+)", p.parent.parent.name)
        df["lr"] = float(m.group(1).rstrip(".")) if m else (0.01 if "std" in p.parent.parent.name else np.nan)
        rows.append(df)
    d = pd.concat(rows)
    lrs = sorted(d.lr.dropna().unique(), reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 5.5 * 0.3937))
    for (sc, sd), g in d.groupby(["scenario", "seed"]):
        col = lr_shade(g.lr.iloc[0], lrs) if lrs else INK2
        ls = "--" if sc.startswith(("S4", "S5", "S6")) else ("-." if sc.startswith("S7") else "-")   # restored-trained dashed, standard pipeline dash-dot
        axes[0].plot(g.epoch[0:20], g.train_loss[0:20], color=col, lw=0.8, alpha=0.8, ls=ls)
        axes[1].plot(g.epoch[0:20], g.val_rank1[0:20], color=col, lw=0.8, alpha=0.8, ls=ls)
    axes[0].set_ylabel("Training loss"); axes[1].set_ylabel("Validation Rank-1 (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=lr_shade(lr, lrs), label=f"learning rate {lr:g}") for lr in lrs]
    handles += [Line2D([], [], color=INK2, ls="-", label="fine-tuned on unrestored images"),
                Line2D([], [], color=INK2, ls="--", label="fine-tuned on restored images"),
                Line2D([], [], color=INK2, ls="-.", label="scenario 7 (standard pipeline)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.5), frameon=False, title="one line per seed")
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    save(fig, out, "fig_training")


# ----------------------------------------------------------------- fig_identity / fig_flips
def fig_identity(identity_dir: Path, out: Path, tag: str):
    need = [identity_dir / f"{n}.npy" for n in ("genuine_unrestored", "impostor_unrestored", "genuine_restored", "impostor_restored")]
    if not all(p.exists() for p in need):
        return
    summ = pd.read_csv(identity_dir / "summary.csv", index_col=0).iloc[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 5 * 0.3937), sharey=True)
    for ax, cond in zip(axes, ("unrestored", "restored")):
        gen, imp = np.load(identity_dir / f"genuine_{cond}.npy"), np.load(identity_dir / f"impostor_{cond}.npy")
        bins = np.linspace(-0.3, 1.0, 80)
        ax.hist(imp, bins=bins, density=True, histtype="stepfilled", color=INK2, alpha=0.25, lw=0, label="impostor")
        ax.hist(gen, bins=bins, density=True, histtype="stepfilled", color=entity_color("gfpgan"), alpha=0.45, lw=0, label="genuine")
        ax.hist(imp, bins=bins, density=True, histtype="step", color=INK2, lw=0.8)
        ax.hist(gen, bins=bins, density=True, histtype="step", color=entity_color("gfpgan"), lw=0.8)
        dp, eer = summ.get(f"{cond}_dprime", np.nan), summ.get(f"{cond}_eer", np.nan)
        ax.set_title(f"{cond} — d′ = {float(dp):.2f}, EER = {100*float(eer):.2f}%")
        ax.set_xlabel("Cosine similarity")
    axes[0].set_ylabel("Density"); axes[0].legend(loc="upper left")
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    save(fig, out, f"fig_identity_{tag}")

    per = identity_dir / "per_image.csv"
    if per.exists():
        d = pd.read_csv(per)
        if {"rank_unrestored", "rank_restored"} <= set(d.columns):
            cu, cr = d.rank_unrestored == 1, d.rank_restored == 1
            cats = [("both correct", (cu & cr).sum()), ("repaired by restoration", (~cu & cr).sum()),
                    ("broken by restoration", (cu & ~cr).sum()), ("both wrong", (~cu & ~cr).sum())]
            cols = [INK2, entity_color("gfpgan"), "#e34948", GRID]
            fig, ax = plt.subplots(figsize=(SINGLE, 2.2 * 0.3937))
            left = 0; n = len(d); small_i = 0
            for (lab, v), c in zip(cats, cols):
                ax.barh([0], [v], left=left, color=c, edgecolor="white", lw=1, height=0.6)
                if v / n > 0.20:
                    ax.text(left + v / 2, 0, f"{lab}\n{v} ({100*v/n:.1f}%)", ha="center", va="center", fontsize=6.5,
                            color="white" if c in (INK2, entity_color("gfpgan"), "#e34948") else INK)
                else:
                    ax.annotate(f"{lab}: {v} ({100*v/n:.1f}%)", xy=(left + v / 2, 0.3), xytext=(left + v / 2, 0.55 + 0.35 * small_i),
                                ha="center", va="bottom", fontsize=6, color=INK2,
                                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
                    small_i += 1
                left += v
            ax.set_ylim(-0.4, 0.6 + 0.35 * max(small_i, 1))
            ax.set_xlim(0, n); ax.set_yticks([]); ax.set_xlabel("Probes (Rank-1 outcome, unrestored → restored)")
            ax.grid(False)
            save(fig, out, f"fig_flips_{tag}")

    corr = identity_dir / "correlation_iqa_vs_identity.csv"
    if corr.exists() and per.exists():
        c = pd.read_csv(corr)
        c = c[c.target == "delta_genuine"] if "delta_genuine" in c.target.values else c
        _fig_iqa_scatter(identity_dir, c, out, tag)


def _fig_iqa_scatter(identity_dir, corr, out, tag):
    d = pd.read_csv(identity_dir / "per_image.csv")
    if "delta_genuine" not in d.columns:
        return
    iqa_files = glob.glob(str(identity_dir.parent / "iqa_*" / "per_image.csv"))
    if not iqa_files:
        return
    iqa = pd.read_csv(iqa_files[0])
    conds = iqa.condition.unique()
    if len(conds) < 2:
        return
    a = iqa[iqa.condition == conds[0]].set_index("image_id"); b = iqa[iqa.condition == conds[1]].set_index("image_id")
    metrics = [m for m in corr.iqa_metric.unique() if m in a.columns][:3]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=(DOUBLE, 5 * 0.3937), sharey=True)
    axes = np.atleast_1d(axes)
    dd = d.set_index("image_id")
    for ax, m, l in zip(axes, metrics, "abc"):
        x = (b[m] - a[m]).reindex(dd.index); y = dd.delta_genuine
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=4, color=entity_color("gfpgan"), alpha=0.35, lw=0)
        ax.axhline(0, color=INK2, lw=0.5); ax.axvline(0, color=INK2, lw=0.5)
        rho = corr[corr.iqa_metric == m].spearman_rho.values
        ax.set_title(f"Δ{m.upper()}  (Spearman ρ = {rho[0]:.2f})" if len(rho) else f"Δ{m.upper()}")
        ax.set_xlabel(f"Δ{m.upper()} (restored − unrestored)")
        panel_label(ax, l)
    axes[0].set_ylabel("Δ genuine cosine score")
    save(fig, out, f"fig_iqa_vs_identity_{tag}")


# ----------------------------------------------------------------- fig_resolution
def fig_resolution(summary_csv: Path, out: Path):
    """summary_csv columns: size_px, restorer, metric, mean, std   (built by the user from
    iqa_synth_*px/summary.csv + identity summaries, or by 11_collect_synth.py)."""
    if not summary_csv.exists():
        return
    d = pd.read_csv(summary_csv)
    if "rec" not in d.columns:
        d["rec"] = ""
    d["rec"] = d["rec"].fillna("")
    panels = [(m, r) for m, r in (("rank1", "arcface"), ("rank1", "adaface"), ("ids", "arcface"), ("ids", "adaface"), ("lpips", ""), ("musiq", ""))
              if ((d.metric == m) & (d.rec == r)).any()] or [(m, "") for m in ("rank1", "ids", "lpips", "musiq") if m in d.metric.values]
    ncol = 3 if len(panels) > 4 else len(panels); nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(DOUBLE, nrow * 5 * 0.3937))
    axes = np.atleast_1d(axes).ravel()
    ylab = {"rank1": "Rank-1 (%)", "ids": "Identity cosine to HR (IDS)", "lpips": "LPIPS (↓)", "musiq": "MUSIQ (↑)"}
    RL = {"arcface": "ArcFace", "adaface": "AdaFace", "": ""}
    for ax, (m, rc), l in zip(axes, panels, "abcdefgh"):
        for r, g in d[(d.metric == m) & (d.rec == rc)].groupby("restorer"):
            g = g.sort_values("size_px")
            ax.errorbar(g.size_px, g["mean"], yerr=g.get("std"), color=entity_color(r), marker="o", ms=3, capsize=1.5, lw=1.1, label=method_name(r))
        ax.set_xscale("log", base=2); ax.set_xticks(sorted(d.size_px.unique())); ax.set_xticklabels(sorted(d.size_px.unique()))
        ax.set_xlabel("Face size (px, shortest side)"); ax.set_ylabel((ylab[m] + (f", {RL[rc]}" if rc else "")))
        panel_label(ax, l)
    for ax in axes[len(panels):]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig_resolution")


# ----------------------------------------------------------------- fig_qualitative
def fig_qualitative(conditions_dir: Path, identity_dir: Path, out: Path, n_each=4, gt_dir: Path | None = None, tag: str = ""):
    from common.io_utils import read_rgb, resize
    worst = identity_dir / "worst_flips_for_figure.csv"
    per = identity_dir / "per_image.csv"
    if not per.exists():
        return
    d = pd.read_csv(per)
    if "rank_unrestored" not in d.columns:
        return
    fixed = d[(d.rank_unrestored > 1) & (d.rank_restored == 1)].sort_values("rank_unrestored", ascending=False).head(n_each)
    broken = pd.read_csv(worst).head(n_each) if worst.exists() else d[(d.rank_unrestored == 1) & (d.rank_restored > 1)].head(n_each)
    cond_dirs = sorted(p for p in conditions_dir.glob("probe__*") if p.is_dir())
    cond_dirs = sorted(cond_dirs, key=lambda p: (0 if "none" in p.name else 1, p.name))
    cols = cond_dirs + ([gt_dir] if gt_dir else [])
    if not cols:
        return

    def plot_group(group, title, suffix):
        rows = list(group.itertuples())
        if not rows:
            return
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(min(DOUBLE, 2.0 * 0.3937 * len(cols)), 1.75 * 0.3937 * len(rows) + 0.3))
        fig.subplots_adjust(wspace=0.08, hspace=0.12, top=0.90, bottom=0.01)
        axes = np.atleast_2d(axes)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                ax = axes[i, j]; ax.axis("off")
                p = next((c / f"{r.image_id}{e}" for e in (".png", ".jpg") if (c / f"{r.image_id}{e}").exists()), None)
                if p:
                    ax.imshow(resize(read_rgb(p), 112, "nearest"))
                if i == 0:
                    t = "Ground truth" if c == gt_dir else method_name(c.name.split("__")[-1])
                    ax.set_title(t.replace(" (", "\n("), fontsize=6, pad=2)
                if j == 0:
                    ax.text(-0.08, 0.5, f"rank {int(r.rank_unrestored)}→{int(r.rank_restored)}", transform=ax.transAxes,
                            rotation=90, va="center", ha="right", fontsize=6, color=INK2)
        fig.suptitle(title, fontsize=7, color=INK2, y=0.975)
        save(fig, out, "fig_qualitative" + (f"_{tag}" if tag else "") + f"_{suffix}")

    plot_group(fixed, "Repaired by Restoration", "repaired")
    plot_group(broken, "Broken by Restoration", "broken")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--identity", nargs="*", default=None, help="identity_* dirs (default: results/identity_*)")
    ap.add_argument("--synth-summary", default="results/synth_summary.csv")
    ap.add_argument("--conditions", default="conditions")
    ap.add_argument("--gt-dir", default=None)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    R, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if (R / "results.csv").exists():
        fig_cmc(R, out); fig_gains_forest(R, out); fig_restorers(R, out)
    fig_training(Path(args.runs), out)
    id_dirs = [Path(p) for p in (args.identity or glob.glob(str(R / "identity_*")))]
    for d in id_dirs:
        if d.is_dir():
            fig_identity(d, out, d.name.replace("identity_", ""))
            fig_qualitative(Path(args.conditions), d, out, gt_dir=Path(args.gt_dir) if args.gt_dir else None, tag=d.name.replace("identity_", ""))
    fig_resolution(Path(args.synth_summary), out)
    print("figures written to", out, ":", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
