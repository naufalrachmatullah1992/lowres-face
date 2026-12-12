#!/usr/bin/env bash
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_s2_restorers; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
R=results; sc=S2_lr0.06
for s in 0 1 2 3 4; do for c in realesrgan codeformer_w0.5; do
  [ -f $R/per_probe/${sc}_${c}_seed${s}_restored.csv ] || run 04_${sc}_${c}_seed$s python 04_eval_identification.py --checkpoint runs/$sc/seed$s/best.pth --backbone r50 --probe-dir conditions/probe__$c --gallery-dir conditions/gallery__$c --scenario ${sc}_$c --seed $s --lr 0.06 --restorer $c --train-input unrestored --test-input restored --out $R
  [ -f $R/per_probe/${sc}_${c}_seed${s}_unrestored.csv ] || cp $R/per_probe/${sc}_seed${s}_unrestored.csv $R/per_probe/${sc}_${c}_seed${s}_unrestored.csv
  python - <<PY
import pandas as pd
r=pd.read_csv("$R/results.csv")
if not ((r.scenario=="${sc}_$c")&(r.seed==$s)&(r.test_input=="unrestored")).any():
    row=r[(r.scenario=="$sc")&(r.seed==$s)&(r.test_input=="unrestored")].iloc[0].copy(); row["scenario"]="${sc}_$c"; row["restorer"]="$c"
    pd.concat([r,row.to_frame().T]).to_csv("$R/results.csv",index=False)
PY
done; done
run 05_stats_raw2 python 05_stats_tests.py --results $R/results.csv --per-probe $R/per_probe --out $R/stats
run 12_dedup_raw2 python 12_exclude_duplicates.py --results $R
run 10_fig_raw2 python 10_make_figures.py --results results --runs runs --conditions conditions --synth-summary results_synth2/synth_summary.csv --out figures
log "S2 RESTORERS FINISHED"
