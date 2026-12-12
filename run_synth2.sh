#!/usr/bin/env bash
# Revised controlled multi-resolution experiment (original LFW, FFHQ frame, true identities), both frozen recognisers
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD" CODEFORMER_ROOT="$PWD/CodeFormer"
STATUS=logs/STATUS_synth2; log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
ARC=models/ms1mv3_arcface_r50_fp16.pth; ADA=models/adaface_ir101_webface4m/adaface_ir101_webface4m.pth
GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan; R=results_synth2
[ -f synth2/gt112/manifest.csv ] || run 08b_synth2 python 08b_synth_lfw_ffhq.py --lfw-dir datasets/lfw_original/lfw --n-ident 1000 --sizes 8 12 16 24 32 --out synth2 --seed 0
for n in 8 12 16 24 32; do I=synth2/${n}px__lr_native/index.csv; O=synth2_cond/${n}px
  [ -f $O/index__none/manifest.csv ] || run 02c_${n}_none python 02c_restore_ffhq_frame.py --index $I --restorer none --out $O
  [ -f $O/index__$GF/manifest.csv ] || run 02c_${n}_gfpgan python 02c_restore_ffhq_frame.py --index $I --restorer gfpgan --weights models/GFPGANv1.4.pth --gfpgan-version 1.4 --fidelity-weight 0.5 --out $O
  [ -f $O/index__$RE/manifest.csv ] || run 02c_${n}_realesrgan python 02c_restore_ffhq_frame.py --index $I --restorer realesrgan --weights models/RealESRGAN_x4plus.pth --out $O
  [ -f $O/index__$CF/manifest.csv ] || run 02c_${n}_codeformer python 02c_restore_ffhq_frame.py --index $I --restorer codeformer --fidelity-weight 0.5 --out $O
  [ -f $R/iqa_synth_${n}px/summary.csv ] || run 06_synth2_$n python 06_iqa_metrics.py --dirs $O/index__none $O/index__$GF $O/index__$CF $O/index__$RE --gt synth2/gt112 --nr niqe musiq --fr psnr ssim lpips --eval-size 112 --out $R/iqa_synth_${n}px
  for rec in arcface adaface; do W=$([ $rec = arcface ] && echo $ARC || echo $ADA); BB=$([ $rec = arcface ] && echo r50 || echo adaface_ir101)
    for c in none $GF $CF $RE; do ti=$([ $c = none ] && echo unrestored || echo restored); tag=synth_${n}px_${rec}_${c}_seed0_$ti
      [ -f $R/per_probe/$tag.csv ] || run 04_synth2_${n}_${rec}_$c python 04_eval_identification.py --checkpoint $W --backbone $BB --probe-dir $O/index__$c --gallery-dir synth2/gt112 \
        --scenario synth_${n}px_${rec}_$c --seed 0 --restorer $c --train-input unrestored --test-input $ti --out $R --exclude-self
    done
    for c in $GF $CF $RE; do [ -f $R/identity_${rec}_${n}px_$c/summary.csv ] || run 07_synth2_${n}_${rec}_$c python 07_identity_analysis.py --checkpoint $W --backbone $BB --recognizer-name ${rec}_frozen \
        --unrestored-probe $O/index__none --restored-probe $O/index__$c --gt-dir synth2/gt112 --out $R/identity_${rec}_${n}px_$c; done
  done
done
log "SYNTH2 FINISHED"
