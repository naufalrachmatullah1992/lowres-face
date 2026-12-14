#!/usr/bin/env bash
# Revision round 2 (IJIES): factorial probe/gallery design recomputed with the embedding and ranking path of the main
# evaluation (04_eval_identification.py), so that its U/U and R/R cells reproduce Tables 5 and 7 exactly.  The round-1
# results normalised the pixels on the GPU and cached the embeddings as float16; either changes one or two near-tied probes.
# usage: bash run_revision_r2.sh raw|lmk
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
PART=${1:?raw or lmk}
STATUS=logs/STATUS_revision_r2x_$PART; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
ARC=arcface_frozen:r50:models/ms1mv3_arcface_r50_fp16.pth
ADA=adaface_frozen:adaface_ir101:models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
S7=""; S2=""; S7L=""
for k in 0 1 2 3 4; do
  S7="$S7 S7_std_seed$k:r50:runs/S7_std/seed$k/best.pth"
  S2="$S2 S2_lr0.06_seed$k:r50:runs/S2_lr0.06/seed$k/best.pth"
  S7L="$S7L S7_std_lmk_seed$k:r50:runs_lmk/S7_std/seed$k/best.pth"
done
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan; OUT=results_factorial_exact; CACHE=emb_cache_exact
if [ "$PART" = raw ]; then
  run r2x_13A_raw_gfpgan python 13_factorial_probe_gallery.py --cond-root conditions --restorers $GF --models $ARC $ADA $S7 $S2 --out $OUT --emb-cache $CACHE
  run r2x_13B_raw_cf_re python 13_factorial_probe_gallery.py --cond-root conditions --restorers $CF $RE --models $ARC $ADA $S7 --out $OUT --emb-cache $CACHE
else
  run r2x_13C_lmk python 13_factorial_probe_gallery.py --cond-root conditions_lmk --restorers $GF $CF $RE --models $ARC $ADA $S7L --identity-tags arcface_frozen adaface_frozen --n-impostor 500 --n-boot 300 --out ${OUT}_lmk --emb-cache $CACHE
fi
log "REVISION R2 $PART FINISHED"
