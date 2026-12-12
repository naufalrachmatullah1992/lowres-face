#!/usr/bin/env python
"""Step 9 — Generate every table and every narrative number from the single
results file.  Nothing in the paper is typed by hand.

    python 09_make_tables.py --results results/results.csv --stats results/stats --out tables

Outputs
    tables/table_main.csv / .md / .tex     mean ± std per (scenario, restorer, train_input, test_input)
    tables/table_gains.csv / .md           ΔRank-K restored − unrestored with 95% CI and p (from step 5)
    tables/narrative.json                  best configuration, mean/max/min gain, per-LR means — for the
                                           Abstract, Sections 3.x and the Conclusion
    tables/audit_trail.csv                 old value (from --old-claims json) vs. regenerated value
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RANKS = ["rank1", "rank20", "rank50"]
KEY = ["scenario", "lr", "restorer", "train_input", "test_input"]


def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}" if not np.isnan(s) else f"{m:.2f}"


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    body = " \\\\\n".join(" & ".join(str(v) for v in r.values) for _, r in df.iterrows())
    return ("\\begin{table}[t]\\centering\\caption{%s}\\label{%s}\n\\begin{tabular}{%s}\\hline\n%s \\\\\\hline\n%s \\\\\\hline\n"
            "\\end{tabular}\\end{table}" % (caption, label, "l" * len(cols), " & ".join(cols), body))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--stats", default="results/stats", help="directory produced by step 5 (optional)")
    ap.add_argument("--old-claims", default=None, help="json {claim_name: old_value} from the submitted paper")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(args.results)

    # ---- main table: mean ± std over seeds
    agg = res.groupby(KEY, dropna=False)[RANKS].agg(["mean", "std", "count"]).reset_index()
    main = agg[KEY].copy()
    main.columns = KEY  # flatten the MultiIndex produced by agg()
    for r in RANKS:
        main[r.replace("rank", "Rank-")] = [fmt(m, s) for m, s in zip(agg[(r, "mean")], agg[(r, "std")])]
    main["n_seeds"] = agg[("rank1", "count")].values
    main.to_csv(out / "table_main.csv", index=False)
    (out / "table_main.md").write_text(to_markdown(main))
    (out / "table_main.tex").write_text(to_latex(main, "Closed-set identification accuracy (\\%) on QMUL-TinyFace, mean $\\pm$ std over seeds.", "tab:main"))

    # ---- gains table: restored − unrestored (inference-time) per scenario, averaged over seeds
    means = res.groupby(KEY, dropna=False)[RANKS].mean().reset_index()
    piv = means.pivot_table(index=["scenario", "lr", "restorer", "train_input"], columns="test_input", values=RANKS)
    gains = pd.DataFrame(index=piv.index)
    for r in RANKS:
        if ("restored" in piv[r]) and ("unrestored" in piv[r]):
            gains[f"delta_{r}"] = piv[r]["restored"] - piv[r]["unrestored"]
    gains = gains.reset_index()
    stats_file = Path(args.stats) / "across_seeds.csv"
    if stats_file.exists():
        st = pd.read_csv(stats_file)
        for k in (1, 20, 50):
            s = st[st["rank"] == k][["scenario", "restorer", "train_input", "ci_lo", "ci_hi", "ttest_p_holm", "stable"]]
            s = s.rename(columns={c: f"{c}_r{k}" for c in ("ci_lo", "ci_hi", "ttest_p_holm", "stable")})
            gains = gains.merge(s, on=["scenario", "restorer", "train_input"], how="left")
    gains.to_csv(out / "table_gains.csv", index=False)
    (out / "table_gains.md").write_text(to_markdown(gains.round(3)))

    # ---- narrative numbers
    rest = means[means.test_input == "restored"]
    best = rest.sort_values("rank1", ascending=False).iloc[0] if len(rest) else None
    narrative = {
        "best_configuration": None if best is None else {k: (float(best[k]) if k in RANKS + ["lr"] else str(best[k]))
                                                          for k in KEY + RANKS},
        "inference_gain_rank1": {
            "mean": float(gains.delta_rank1.mean()) if "delta_rank1" in gains else None,
            "min": float(gains.delta_rank1.min()) if "delta_rank1" in gains else None,
            "max": float(gains.delta_rank1.max()) if "delta_rank1" in gains else None,
            "argmax_scenario": str(gains.loc[gains.delta_rank1.idxmax(), "scenario"]) if "delta_rank1" in gains else None,
            "all_positive": bool((gains.delta_rank1 > 0).all()) if "delta_rank1" in gains else None,
        },
        "inference_gain_by_lr_rank1": {str(k): float(v) for k, v in gains.groupby("lr").delta_rank1.mean().items()}
        if "delta_rank1" in gains and "lr" in gains else {},
    }
    # full pipeline (restored train + restored test) vs no restoration at all (unrestored train + unrestored test), same lr
    fp = []
    for lr, g in means.groupby("lr"):
        a = g[(g.train_input == "restored") & (g.test_input == "restored")]
        b = g[(g.train_input == "unrestored") & (g.test_input == "unrestored")]
        if len(a) and len(b):
            fp.append({"lr": float(lr), **{f"delta_{r}": float(a[r].values[0] - b[r].values[0]) for r in RANKS}})
    narrative["full_pipeline_vs_no_restoration"] = fp
    json.dump(narrative, open(out / "narrative.json", "w"), indent=2)

    # ---- audit trail vs. old paper claims
    if args.old_claims:
        old = json.load(open(args.old_claims))
        flat = {}
        if narrative["best_configuration"]:
            for r in RANKS:
                flat[f"best_{r}"] = narrative["best_configuration"][r]
            flat["best_scenario"] = narrative["best_configuration"]["scenario"]
        for k, v in narrative["inference_gain_rank1"].items():
            flat[f"gain_rank1_{k}"] = v
        rows = [{"claim": k, "old_value": old[k], "new_value": flat.get(k), "changed": str(old[k]) != str(flat.get(k))} for k in old]
        pd.DataFrame(rows).to_csv(out / "audit_trail.csv", index=False)

    print(main.to_string(index=False))
    print(json.dumps(narrative, indent=2))


if __name__ == "__main__":
    main()
