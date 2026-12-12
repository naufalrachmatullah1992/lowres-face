#!/usr/bin/env bash
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_lmk_fix; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
ARC=models/ms1mv3_arcface_r50_fp16.pth; ADA=models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth; O=conditions_lmk; RS=results_lmk_sweep; R=results_lmk
for rec in arcface adaface; do W=$([ $rec = arcface ] && echo $ARC || echo $ADA); BB=$([ $rec = arcface ] && echo r50 || echo adaface_ir101)
  for c in codeformer_w0.5 realesrgan; do
    run 04_sw_${rec}_$c python 04_eval_identification.py --checkpoint $W --backbone $BB --probe-dir $O/probe__$c --gallery-dir $O/gallery_match__$c --scenario sweep_${rec}_$c --seed 0 --restorer $c --train-input unrestored --test-input restored --out $RS
  done
  for c in gfpgan_v1.4_w0.5 codeformer_w0.5 realesrgan; do
    run 07_mates_${rec}_$c python 07_identity_analysis.py --checkpoint $W --backbone $BB --recognizer-name ${rec}_frozen --unrestored-probe $O/probe__none --restored-probe $O/probe__$c --unrestored-gallery $O/gallery_match__none --restored-gallery $O/gallery_match__$c --iqa $R/iqa_tinyface/per_image.csv --out $R/identity_${rec}_${c}_mates
  done
done
# raw pipeline: identity/qualitative figure basis = scenario 2 median seed (seed 2)
run 07_raw_gfpgan_S2 python 07_identity_analysis.py --checkpoint $ARC --backbone r50 --recognizer-name arcface_ms1mv3_r50_frozen --unrestored-probe conditions/probe__none --restored-probe conditions/probe__gfpgan_v1.4_w0.5 --unrestored-gallery conditions/gallery__none --restored-gallery conditions/gallery__gfpgan_v1.4_w0.5 --per-probe-u results/per_probe/S2_lr0.06_seed2_unrestored.csv --per-probe-r results/per_probe/S2_lr0.06_seed2_restored.csv --iqa results/iqa_tinyface/per_image.csv --out results/identity_gfpgan_v1.4_w0.5
run 12_dedup_lmk python 12_exclude_duplicates.py --results $R
run 10_fig_raw python 10_make_figures.py --results results --runs runs --conditions conditions --synth-summary results_synth2/synth_summary.csv --out figures
run 10_fig_lmk python 10_make_figures.py --results $R --runs runs_lmk --conditions $O --synth-summary results_synth2/synth_summary.csv --out figures_lmk --identity $R/identity_arcface_gfpgan_v1.4_w0.5 $R/identity_adaface_gfpgan_v1.4_w0.5 $R/identity_arcface_codeformer_w0.5 $R/identity_arcface_realesrgan
log "FIX FINISHED"
