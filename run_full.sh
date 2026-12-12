#!/usr/bin/env bash
# Full revision pipeline on the real data (TinyFace + LFW + FFHQ). Logs in logs/, status in logs/STATUS.
# Every step is idempotent-ish: completed restoration conditions are skipped via manifest.csv.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" CODEFORMER_ROOT="$PWD/CodeFormer"
mkdir -p logs results tables figures
STATUS=logs/STATUS
log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }

GFPGAN_W=models/GFPGANv1.4.pth
ESRGAN_W=models/RealESRGAN_x4plus.pth
ARCFACE_W=models/ms1mv3_arcface_r50_fp16.pth
SEEDS="0 1 2 3 4"
IDX="splits/train.csv splits/val.csv splits/probe.csv splits/gallery.csv"
GF=gfpgan_v1.4_w0.5
CF=codeformer_w0.5
RE=realesrgan

# ---- wait for the 'none' condition started separately
log "waiting for conditions/gallery__none/manifest.csv"
until [ -f conditions/gallery__none/manifest.csv ]; do sleep 30; done
log "none condition ready"

# ---- restorers; built once, resumable
[ -f conditions/gallery__$GF/manifest.csv ] || run 02_gfpgan python 02_preprocess_restore.py --index $IDX --restorer gfpgan --weights $GFPGAN_W --gfpgan-version 1.4 --fidelity-weight 0.5 --out conditions --resume
[ -f conditions/gallery__$RE/manifest.csv ] || run 02_realesrgan python 02_preprocess_restore.py --index $IDX --restorer realesrgan --weights $ESRGAN_W --out conditions --resume
[ -f conditions/gallery__$CF/manifest.csv ] || run 02_codeformer python 02_preprocess_restore.py --index $IDX --restorer codeformer --fidelity-weight 0.5 --out conditions --resume --chunk 2000
for c in $GF $RE $CF; do run 02_check_$c python 02_preprocess_restore.py --check-identical conditions/probe__none conditions/probe__$c; done

# ---- fine-tuning: 6 grid scenarios x 5 seeds
for cfg in configs/S?_lr*.yaml; do
  name=$(basename "$cfg" .yaml)
  tc=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['train_condition'])")
  case "$tc" in unrestored) tdir=conditions/train__none; vdir=conditions/val__none ;; restored:*) r=${tc#restored:}; tdir=conditions/train__$r; vdir=conditions/val__$r ;; esac
  for s in $SEEDS; do
    [ -f runs/$name/seed$s/run_meta.json ] && continue
    run 03_${name}_seed$s python 03_finetune_arcface.py --config "$cfg" --train-dir "$tdir" --val-dir "$vdir" --out runs/$name --seeds $s
  done
done

# ---- evaluation with per-probe outputs: GFP-GAN restored vs unrestored for all scenarios
eval_one() { # name seed lr train_input cond test_input restorer
  local tag="$1_seed$2_$6"
  [ -f results/per_probe/$tag.csv ] && return 0
  run 04_$tag python 04_eval_identification.py --checkpoint runs/$1/seed$2/best.pth --backbone r50 \
    --probe-dir conditions/probe__$5 --gallery-dir conditions/gallery__$5 \
    --scenario $1 --seed $2 --lr $3 --restorer $7 --train-input $4 --test-input $6 --out results
}
for cfg in configs/S?_lr*.yaml; do
  name=$(basename "$cfg" .yaml)
  lr=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['lr_backbone'])")
  tc=$(python -c "import yaml;c=yaml.safe_load(open('$cfg'))['train_condition'];print('restored' if c.startswith('restored') else 'unrestored')")
  for s in $SEEDS; do
    eval_one $name $s $lr $tc none unrestored gfpgan_v1.4
    eval_one $name $s $lr $tc $GF restored gfpgan_v1.4
  done
done
# head-to-head restorers at lr=0.006 (unrestored-trained model S3): other restorers as test input
for s in $SEEDS; do
  for c in $RE $CF; do
    tag="S3_lr0.006_${c}_seed${s}_restored"
    [ -f results/per_probe/$tag.csv ] || run 04_$tag python 04_eval_identification.py --checkpoint runs/S3_lr0.006/seed$s/best.pth --backbone r50 \
      --probe-dir conditions/probe__$c --gallery-dir conditions/gallery__$c --scenario S3_lr0.006_$c --seed $s --lr 0.006 \
      --restorer $c --train-input unrestored --test-input restored --out results
    [ -f results/per_probe/S3_lr0.006_${c}_seed${s}_unrestored.csv ] || cp results/per_probe/S3_lr0.006_seed${s}_unrestored.csv results/per_probe/S3_lr0.006_${c}_seed${s}_unrestored.csv
    python - <<EOF
import pandas as pd
r=pd.read_csv("results/results.csv")
if not ((r.scenario=="S3_lr0.006_$c")&(r.seed==$s)&(r.test_input=="unrestored")).any():
    row=r[(r.scenario=="S3_lr0.006")&(r.seed==$s)&(r.test_input=="unrestored")].iloc[0].copy()
    row["scenario"]="S3_lr0.006_$c"; row["restorer"]="$c"
    pd.concat([r,row.to_frame().T]).to_csv("results/results.csv",index=False)
EOF
  done
done

# ---- statistics
run 05_stats python 05_stats_tests.py --results results/results.csv --per-probe results/per_probe --out results/stats

# ---- restoration quality beyond NIQE on the probe set
[ -f results/iqa_tinyface/summary.csv ] || run 06_iqa_tinyface python 06_iqa_metrics.py --dirs conditions/probe__none conditions/probe__$GF conditions/probe__$CF conditions/probe__$RE \
  --nr niqe brisque musiq clipiqa --eval-size 112 --fid-ref datasets/FFHQ_5k --out results/iqa_tinyface

# ---- identity analysis with the frozen pre-trained recogniser
for c in $GF $CF $RE; do
  run 07_identity_$c python 07_identity_analysis.py --checkpoint $ARCFACE_W --backbone r50 --recognizer-name arcface_ms1mv3_r50_frozen \
    --unrestored-probe conditions/probe__none --restored-probe conditions/probe__$c \
    --unrestored-gallery conditions/gallery__none --restored-gallery conditions/gallery__$c \
    --per-probe-u results/per_probe/S6_lr0.006_seed0_unrestored.csv --per-probe-r results/per_probe/S6_lr0.006_seed0_restored.csv \
    --iqa results/iqa_tinyface/per_image.csv --out results/identity_$c
done

# ---- controlled multi-resolution experiment with ground truth: LFW positive pairs
[ -f synth/gt/manifest.csv ] || run 08_synth python 08_synthetic_degradation.py --hr-dir datasets/lfw --ann datasets/lfw/lfw_ann.txt --sizes 8 12 16 24 32 --max-images 2000 --out synth --seed 0
for n in 8 12 16 24 32; do
  [ -f synth_cond/${n}px/index__$GF/manifest.csv ] || run 02_synth_${n}_gfpgan python 02_preprocess_restore.py --index synth/${n}px__lr_native/index.csv --restorer gfpgan --weights $GFPGAN_W --out synth_cond/${n}px --resume
  [ -f synth_cond/${n}px/index__$RE/manifest.csv ] || run 02_synth_${n}_realesrgan python 02_preprocess_restore.py --index synth/${n}px__lr_native/index.csv --restorer realesrgan --weights $ESRGAN_W --out synth_cond/${n}px --resume
  [ -f synth_cond/${n}px/index__$CF/manifest.csv ] || run 02_synth_${n}_codeformer python 02_preprocess_restore.py --index synth/${n}px__lr_native/index.csv --restorer codeformer --fidelity-weight 0.5 --out synth_cond/${n}px --resume
  [ -f results/iqa_synth_${n}px/summary.csv ] || run 06_iqa_synth_${n} python 06_iqa_metrics.py --dirs synth/${n}px__lr synth_cond/${n}px/index__$GF synth_cond/${n}px/index__$CF synth_cond/${n}px/index__$RE \
    --gt synth/gt --nr niqe musiq --fr psnr ssim lpips --eval-size 112 --out results/iqa_synth_${n}px
  # cross-resolution identification LR probe -> HR gallery with the frozen recogniser
  [ -f results_synth/per_probe/synth_${n}px_seed0_unrestored.csv ] || run 04_synth_${n}_lr python 04_eval_identification.py --checkpoint $ARCFACE_W --backbone r50 --probe-dir synth/${n}px__lr --gallery-dir synth/gt \
    --scenario synth_${n}px --seed 0 --restorer none --train-input unrestored --test-input unrestored --out results_synth
  for c in $GF $CF $RE; do
    [ -f results_synth/per_probe/synth_${n}px_${c}_seed0_restored.csv ] || run 04_synth_${n}_$c python 04_eval_identification.py --checkpoint $ARCFACE_W --backbone r50 --probe-dir synth_cond/${n}px/index__$c --gallery-dir synth/gt \
      --scenario synth_${n}px_$c --seed 0 --restorer $c --train-input unrestored --test-input restored --out results_synth
  done
  run 07_identity_synth_${n} python 07_identity_analysis.py --checkpoint $ARCFACE_W --backbone r50 --recognizer-name arcface_ms1mv3_r50_frozen \
    --unrestored-probe synth/${n}px__lr --restored-probe synth_cond/${n}px/index__$GF --gt-dir synth/gt --out results/identity_synth_${n}px_gfpgan
done

# ---- tables, audit trail and figures
run 09_tables python 09_make_tables.py --results results/results.csv --stats results/stats --out tables
run 11_collect python 11_collect_synth.py --results results
run 10_figures python 10_make_figures.py --results results --runs runs --conditions conditions --synth-summary results/synth_summary.csv --out figures
log "PIPELINE FINISHED"
