#!/usr/bin/env bash
# Revision round 1 (IJIES): factorial probe/gallery design, aligned-subset analysis, clustered identity statistics.
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_revision_r1; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
ARC=arcface_frozen:r50:models/ms1mv3_arcface_r50_fp16.pth
ADA=adaface_frozen:adaface_ir101:models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
S7=""; S2=""; S7L=""
for k in 0 1 2 3 4; do
  S7="$S7 S7_std_seed$k:r50:runs/S7_std/seed$k/best.pth"
  S2="$S2 S2_lr0.06_seed$k:r50:runs/S2_lr0.06/seed$k/best.pth"
  S7L="$S7L S7_std_lmk_seed$k:r50:runs_lmk/S7_std/seed$k/best.pth"
done
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan; OUT=results_factorial
# Phase A: raw-crop pipeline, GFP-GAN, all 12 checkpoints (fixed-gallery question for the main restorer)
run 13A_raw_gfpgan python 13_factorial_probe_gallery.py --cond-root conditions --restorers $GF --models $ARC $ADA $S7 $S2 --out $OUT
# Phase B: raw-crop pipeline, CodeFormer + Real-ESRGAN, frozen + scenario 7 (gallery__none embeddings reused from cache)
run 13B_raw_cf_re python 13_factorial_probe_gallery.py --cond-root conditions --restorers $CF $RE --models $ARC $ADA $S7 --out $OUT
# Phase C: landmark-aligned pipeline, frozen recognisers (det_ok subsets + clustered identity statistics) and scenario 7 aligned models
run 13C_lmk python 13_factorial_probe_gallery.py --cond-root conditions_lmk --restorers $GF $CF $RE --models $ARC $ADA $S7L --identity-tags arcface_frozen adaface_frozen --n-impostor 500 --n-boot 300 --out $OUT
log "REVISION R1 FINISHED"
