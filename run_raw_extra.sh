#!/usr/bin/env bash
# Raw-crop pipeline additions for the revision: scenario 7 (standard recipe), AdaFace zero-shot on raw crops, stats + duplicate exclusion
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_raw_extra; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
ARC=models/ms1mv3_arcface_r50_fp16.pth; ADA=models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan; R=results
for s in 0 1 2 3 4; do [ -f runs/S7_std/seed$s/run_meta.json ] || run 03_S7_std_seed$s python 03_finetune_arcface.py --config configs/S7_std.yaml --train-dir conditions/train__none --val-dir conditions/val__none --out runs/S7_std --seeds $s; done
ev() { local tag=$1; [ -f $R/per_probe/$tag.csv ] && return 0
  run 04_$tag python 04_eval_identification.py --checkpoint $2 --backbone $3 --probe-dir conditions/probe__$9 --gallery-dir conditions/gallery__$9 --scenario $4 --seed $5 --lr $6 --restorer $7 --train-input unrestored --test-input $8 --out $R; }
for s in 0 1 2 3 4; do
  ev S7_std_seed${s}_unrestored runs/S7_std/seed$s/best.pth r50 S7_std $s 0.01 gfpgan_v1.4 unrestored none
  ev S7_std_seed${s}_restored   runs/S7_std/seed$s/best.pth r50 S7_std $s 0.01 gfpgan_v1.4 restored $GF
  for c in $RE $CF; do
    ev S7_std_${c}_seed${s}_restored runs/S7_std/seed$s/best.pth r50 S7_std_$c $s 0.01 $c restored $c
    [ -f $R/per_probe/S7_std_${c}_seed${s}_unrestored.csv ] || cp $R/per_probe/S7_std_seed${s}_unrestored.csv $R/per_probe/S7_std_${c}_seed${s}_unrestored.csv
    python - <<PY
import pandas as pd
r=pd.read_csv("$R/results.csv")
if not ((r.scenario=="S7_std_$c")&(r.seed==$s)&(r.test_input=="unrestored")).any():
    row=r[(r.scenario=="S7_std")&(r.seed==$s)&(r.test_input=="unrestored")].iloc[0].copy(); row["scenario"]="S7_std_$c"; row["restorer"]="$c"
    pd.concat([r,row.to_frame().T]).to_csv("$R/results.csv",index=False)
PY
  done
done
# AdaFace zero-shot on raw crops (full protocol)
ev S0_adaface_seed0_unrestored $ADA adaface_ir101 S0_adaface 0 nan none unrestored none
for c in $GF $CF $RE; do ev S0_adaface_${c}_seed0_restored $ADA adaface_ir101 S0_adaface_$c 0 nan $c restored $c; done
run 05_stats_raw python 05_stats_tests.py --results $R/results.csv --per-probe $R/per_probe --out $R/stats
run 12_dedup_raw python 12_exclude_duplicates.py --results $R
log "RAW_EXTRA FINISHED"
