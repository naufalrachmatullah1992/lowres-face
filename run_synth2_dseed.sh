#!/usr/bin/env bash
# Revision round 1 (Reviewer 2, comment 6): repeat the controlled LFW experiment with a new degradation realization.
# usage: bash run_synth2_dseed.sh <degradation seed>   (seed 0 = the original run in synth2/, results_synth2/)
# Same 2,000 images / 1,000 identities, same ground-truth gallery (synth2/gt112); only the random blur / noise / JPEG draw differs.
# Outputs: synth2_d<k>/, synth2_cond_d<k>/, results_synth2_d<k>/ (per-probe ranks tagged seed<k>). IQA metrics are not recomputed.
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD" CODEFORMER_ROOT="$PWD/CodeFormer"
K=${1:?degradation seed}; S=synth2_d$K; C=synth2_cond_d$K; R=results_synth2_d$K
STATUS=logs/STATUS_synth2_d$K; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/${name}_d$K.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/${name}_d$K.log)"; return 1; fi; }
ARC=models/ms1mv3_arcface_r50_fp16.pth; ADA=models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan
[ -f $S/gt112/manifest.csv ] || run 08b_synth2 python 08b_synth_lfw_ffhq.py --lfw-dir datasets/lfw_original/lfw --n-ident 1000 --sizes 8 12 16 24 32 --out $S --seed $K
# the selection must be identical to the original run so that the ground-truth gallery is shared
if ! cmp -s <(cut -d, -f1 synth2/gt112/manifest.csv) <(cut -d, -f1 $S/gt112/manifest.csv); then log "FAIL  selection differs from synth2/"; exit 1; fi
for n in 8 12 16 24 32; do I=$S/${n}px__lr_native/index.csv; O=$C/${n}px
  [ -f $O/index__none/manifest.csv ] || run 02c_${n}_none python 02c_restore_ffhq_frame.py --index $I --restorer none --out $O
  [ -f $O/index__$GF/manifest.csv ] || run 02c_${n}_gfpgan python 02c_restore_ffhq_frame.py --index $I --restorer gfpgan --weights models/GFPGANv1.4.pth --gfpgan-version 1.4 --fidelity-weight 0.5 --out $O
  [ -f $O/index__$RE/manifest.csv ] || run 02c_${n}_realesrgan python 02c_restore_ffhq_frame.py --index $I --restorer realesrgan --weights models/RealESRGAN_x4plus.pth --out $O
  [ -f $O/index__$CF/manifest.csv ] || run 02c_${n}_codeformer python 02c_restore_ffhq_frame.py --index $I --restorer codeformer --fidelity-weight 0.5 --out $O
  for rec in arcface adaface; do W=$([ $rec = arcface ] && echo $ARC || echo $ADA); BB=$([ $rec = arcface ] && echo r50 || echo adaface_ir101)
    for c in none $GF $CF $RE; do ti=$([ $c = none ] && echo unrestored || echo restored); tag=synth_${n}px_${rec}_${c}_seed${K}_$ti
      [ -f $R/per_probe/$tag.csv ] || run 04_synth2_${n}_${rec}_$c python 04_eval_identification.py --checkpoint $W --backbone $BB --probe-dir $O/index__$c --gallery-dir synth2/gt112 \
        --scenario synth_${n}px_${rec}_$c --seed $K --restorer $c --train-input unrestored --test-input $ti --out $R --exclude-self
    done
  done
done
log "SYNTH2 DSEED $K FINISHED"
