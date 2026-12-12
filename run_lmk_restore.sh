#!/usr/bin/env bash
# Round-1 revision, part A: landmark-aligned conditions (all partitions) + fidelity-weight sweeps (probe + mates gallery only)
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD" CODEFORMER_ROOT="$PWD/CodeFormer"
STATUS=logs/STATUS_lmk_restore; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
IDX="splits/train.csv splits/val.csv splits/probe.csv splits/gallery.csv"; SW="splits/probe.csv splits/gallery_match.csv"; O=conditions_lmk
GF=models/GFPGANv1.4.pth; RE=models/RealESRGAN_x4plus.pth
[ -f $O/gallery__none/manifest.csv ] || run 02b_none python 02b_align_restore.py --index $IDX --restorer none --out $O --resume
[ -f $O/gallery__gfpgan_v1.4_w0.5/manifest.csv ] || run 02b_gfpgan python 02b_align_restore.py --index $IDX --restorer gfpgan --weights $GF --gfpgan-version 1.4 --fidelity-weight 0.5 --out $O --resume
[ -f $O/gallery__realesrgan/manifest.csv ] || run 02b_realesrgan python 02b_align_restore.py --index $IDX --restorer realesrgan --weights $RE --out $O --resume
[ -f $O/gallery__codeformer_w0.5/manifest.csv ] || run 02b_codeformer python 02b_align_restore.py --index $IDX --restorer codeformer --fidelity-weight 0.5 --out $O --resume --chunk 2000
# fidelity sweeps (probe + mates gallery)
[ -f $O/gallery_match__gfpgan_v1.4_w1.0/manifest.csv ] || run 02b_gfpgan_w1 python 02b_align_restore.py --index $SW --restorer gfpgan --weights $GF --gfpgan-version 1.4 --fidelity-weight 1.0 --out $O --resume
for w in 0.7 1.0; do [ -f $O/gallery_match__codeformer_w$w/manifest.csv ] || run 02b_codeformer_w$w python 02b_align_restore.py --index $SW --restorer codeformer --fidelity-weight $w --out $O --resume --chunk 2000; done
for c in gfpgan_v1.4_w0.5 realesrgan codeformer_w0.5; do run 02b_check_$c python 02_preprocess_restore.py --check-identical $O/probe__none $O/probe__$c; done
log "RESTORE FINISHED"
