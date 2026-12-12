"""Publication figure style shared by all plots (journal, print-first).

Rules applied everywhere:
  * colour follows the ENTITY (restorer / condition), never the rank or order of
    appearance, so the same method has the same colour in every figure;
  * categorical hues come from a validated colour-blind-safe set, in fixed order;
    conditions are additionally encoded by line style / marker (never colour alone);
  * magnitude (learning rate) uses ONE hue, light → dark;
  * one y-axis per panel (no dual axes); recessive grid; thin marks; direct labels
    where they fit, legend otherwise;
  * sizes follow a two-column journal: single column 8.5 cm, double column 17.8 cm,
    8 pt text, output as vector PDF + 300-dpi PNG.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

CM = 1 / 2.54
SINGLE, DOUBLE = 8.5 * CM, 17.8 * CM

# categorical slots (validated adjacent-pair CVD-safe order) + neutrals
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"

# entity → colour (fixed; extend here, never ad hoc in a plot)
ENTITY = {
    "unrestored": INK2, "none": INK2, "bicubic": INK2, "lr": INK2,
    "gfpgan": SLOT[0], "codeformer": SLOT[1], "realesrgan": SLOT[2], "restoreformer": SLOT[3],
    "gt": INK, "hr": INK, "restored": SLOT[0],
}
# condition → line style / marker (secondary encoding)
STYLE = {"unrestored": dict(ls="--", marker="o"), "restored": dict(ls="-", marker="s")}
# learning rate → one hue, light → dark (sequential)
LR_SHADES = ["#8e5bc4", "#00897b", "#8d5524", "#c2185b"]   # three distinct colour-blind-safe hues (largest LR first)


def entity_color(name: str) -> str:
    key = str(name).lower()
    for k, v in ENTITY.items():
        if key.startswith(k):
            return v
    return MUTED


def pretty(name: str) -> str:
    key = str(name).lower()
    table = {"none": "Unrestored (bicubic)", "unrestored": "Unrestored", "restored": "Restored", "lr": "LR input",
             "gfpgan": "GFP-GAN", "codeformer": "CodeFormer", "realesrgan": "Real-ESRGAN", "gt": "Ground truth"}
    for k, v in table.items():
        if key.startswith(k):
            suffix = str(name)[len(k):].replace("_", " ").strip()
            return f"{v} {suffix}".strip()
    return str(name)


def use_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 2.0,
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType → editable text in Illustrator
    })


def save(fig, out_dir: str | Path, name: str) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)


def panel_label(ax, letter: str) -> None:
    # ax.text(0.5, -0.27, l, transform=ax.transAxes, ha="center", va="top", fontsize=9, fontweight="bold", color=INK, clip_on=False)
    ax.text(0.5, -0.27, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="center")
