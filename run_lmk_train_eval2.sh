#!/usr/bin/env bash
# Round-1 revision, part B: fine-tuning S1-S7 on aligned data, evaluations (ArcFace fine-tuned, zero-shot ArcFace + AdaFace), stats, IQA, identity
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_lmk_train; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
waitfor() { log "waiting for $1"; until [ -f "$1" ]; do sleep 60; done; }
O=conditions_lmk; R=results_lmk; RUNS=runs_lmk; SEEDS="0 1 2 3 4"
ARC=models/ms1mv3_arcface_r50_fp16.pth; ADA=models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan
mkdir -p $R logs
# ---- fine-tuning (needs train/val none + gfpgan)
waitfor $O/val__$GF/manifest.csv
for cfg in configs/S1_lr0.6.yaml configs/S2_lr0.06.yaml configs/S3_lr0.006.yaml configs/S4_lr0.6.yaml configs/S7_std.yaml; do
  name=$(basename "$cfg" .yaml)
  tc=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['train_condition'])")
  case "$tc" in unrestored) tdir=$O/train__none; vdir=$O/val__none ;; restored:*) r=${tc#restored:}; tdir=$O/train__$r; vdir=$O/val__$r ;; esac
  for s in $SEEDS; do [ -f $RUNS/$name/seed$s/run_meta.json ] && continue
    run 03_lmk_${name}_seed$s python 03_finetune_arcface.py --config "$cfg" --train-dir "$tdir" --val-dir "$vdir" --out $RUNS/$name --seeds $s; done
done
# ---- evaluations
ev() { # tag checkpoint backbone scenario seed lr restorer train_input test_input cond [extra]
  local tag=$1; [ -f $R/per_probe/$tag.csv ] && return 0
  run 04_lmk_$tag python 04_eval_identification.py --checkpoint $2 --backbone $3 --probe-dir $O/probe__${10} --gallery-dir $O/gallery__${10} \
    --scenario $4 --seed $5 --lr $6 --restorer $7 --train-input $8 --test-input $9 --out $R "${@:11}"
}
waitfor $O/gallery__$GF/manifest.csv
for cfg in configs/S1_lr0.6.yaml configs/S2_lr0.06.yaml configs/S3_lr0.006.yaml configs/S4_lr0.6.yaml configs/S7_std.yaml; do
  name=$(basename "$cfg" .yaml); lr=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['lr_backbone'])")
  tc=$(python -c "import yaml;c=yaml.safe_load(open('$cfg'))['train_condition'];print('restored' if c.startswith('restored') else 'unrestored')")
  for s in $SEEDS; do
    ev ${name}_seed${s}_unrestored $RUNS/$name/seed$s/best.pth r50 $name $s $lr gfpgan_v1.4 $tc unrestored none
    ev ${name}_seed${s}_restored   $RUNS/$name/seed$s/best.pth r50 $name $s $lr gfpgan_v1.4 $tc restored $GF
  done
done
# zero-shot ArcFace + AdaFace, full protocol
ev S0_arcface_seed0_unrestored $ARC r50 S0_arcface 0 nan none unrestored unrestored none
ev S0_adaface_seed0_unrestored $ADA adaface_ir101 S0_adaface 0 nan none unrestored unrestored none
for c in $GF $CF $RE; do
  waitfor $O/gallery__$c/manifest.csv
  ev S0_arcface_${c}_seed0_restored $ARC r50 S0_arcface_$c 0 nan $c unrestored restored $c
  ev S0_adaface_${c}_seed0_restored $ADA adaface_ir101 S0_adaface_$c 0 nan $c unrestored restored $c
done
# head-to-head restorers on fine-tuned S2, S3, S7 (unrestored-trained)
for sc in S2_lr0.06 S7_std; do lr=$(python -c "import yaml;print(yaml.safe_load(open('configs/$sc.yaml'))['lr_backbone'])")
  for c in $RE $CF; do for s in $SEEDS; do
    ev ${sc}_${c}_seed${s}_restored $RUNS/$sc/seed$s/best.pth r50 ${sc}_$c $s $lr $c unrestored restored $c
    [ -f $R/per_probe/${sc}_${c}_seed${s}_unrestored.csv ] || cp $R/per_probe/${sc}_seed${s}_unrestored.csv $R/per_probe/${sc}_${c}_seed${s}_unrestored.csv
    python - <<PY
import pandas as pd
r=pd.read_csv("$R/results.csv")
if not ((r.scenario=="${sc}_$c")&(r.seed==$s)&(r.test_input=="unrestored")).any():
    row=r[(r.scenario=="$sc")&(r.seed==$s)&(r.test_input=="unrestored")].iloc[0].copy(); row["scenario"]="${sc}_$c"; row["restorer"]="$c"
    pd.concat([r,row.to_frame().T]).to_csv("$R/results.csv",index=False)
PY
  done; done
done
# fidelity sweeps: zero-shot both recognisers, mates-only gallery
RS=results_lmk_sweep; mkdir -p $RS
evs() { local tag=$1; [ -f $RS/per_probe/$tag.csv ] && return 0
  run 04_sw_$tag python 04_eval_identification.py --checkpoint $2 --backbone $3 --probe-dir $O/probe__$4 --gallery-dir $O/gallery_match__$4 --scenario $5 --seed 0 --restorer $4 --train-input unrestored --test-input $6 --out $RS; }
waitfor $O/gallery_match__codeformer_w1.0/manifest.csv
for c in none $GF gfpgan_v1.4_w1.0 $CF codeformer_w0.7 codeformer_w1.0 $RE; do ti=$([ $c = none ] && echo unrestored || echo restored)
  evs arcface_${c}_seed0_$ti $ARC r50 $c sweep_arcface_$c $ti
  evs adaface_${c}_seed0_$ti $ADA adaface_ir101 $c sweep_adaface_$c $ti
done
# ---- stats, IQA, identity (both recognisers)
run 05_lmk_stats python 05_stats_tests.py --results $R/results.csv --per-probe $R/per_probe --out $R/stats
[ -f $R/iqa_tinyface/summary.csv ] || run 06_lmk_iqa python 06_iqa_metrics.py --dirs $O/probe__none $O/probe__$GF $O/probe__gfpgan_v1.4_w1.0 $O/probe__$CF $O/probe__codeformer_w0.7 $O/probe__codeformer_w1.0 $O/probe__$RE --nr niqe brisque musiq clipiqa --eval-size 112 --out $R/iqa_tinyface
for rec in arcface adaface; do W=$([ $rec = arcface ] && echo $ARC || echo $ADA); BB=$([ $rec = arcface ] && echo r50 || echo adaface_ir101)
  for c in $GF $CF $RE; do
    run 07_lmk_${rec}_$c python 07_identity_analysis.py --checkpoint $W --backbone $BB --recognizer-name ${rec}_frozen --unrestored-probe $O/probe__none --restored-probe $O/probe__$c \
      --unrestored-gallery $O/gallery__none --restored-gallery $O/gallery__$c --per-probe-u $R/per_probe/S2_lr0.06_seed0_unrestored.csv --per-probe-r $R/per_probe/S2_lr0.06_seed0_restored.csv \
      --iqa $R/iqa_tinyface/per_image.csv --out $R/identity_${rec}_$c
  done
  for c in gfpgan_v1.4_w1.0 codeformer_w0.7 codeformer_w1.0; do   # sweeps: mates-only gallery
    run 07_lmk_${rec}_$c python 07_identity_analysis.py --checkpoint $W --backbone $BB --recognizer-name ${rec}_frozen --unrestored-probe $O/probe__none --restored-probe $O/probe__$c \
      --unrestored-gallery $O/gallery_match__none --restored-gallery $O/gallery_match__$c --iqa $R/iqa_tinyface/per_image.csv --out $R/identity_${rec}_$c
  done
done
log "TRAIN_EVAL FINISHED"
