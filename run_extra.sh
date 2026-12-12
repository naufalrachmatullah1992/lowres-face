#!/usr/bin/env bash
# Extra evaluations after run_full.sh: (a) zero-shot pre-trained ArcFace baseline, (b) mates-only gallery (no distractors)
set -uo pipefail
cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
STATUS=logs/STATUS_extra
log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
run() { local name=$1; shift; log "START $name"; if "$@" > "logs/$name.log" 2>&1; then log "DONE  $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi; }
W=models/ms1mv3_arcface_r50_fp16.pth; GF=gfpgan_v1.4_w0.5; CF=codeformer_w0.5; RE=realesrgan
# (a) zero-shot, full protocol
run 04_S0_none python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions/probe__none --gallery-dir conditions/gallery__none --scenario S0_pretrained --seed 0 --restorer none --train-input unrestored --test-input unrestored --out results
for c in $GF $CF $RE; do
  run 04_S0_$c python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions/probe__$c --gallery-dir conditions/gallery__$c --scenario S0_pretrained_$c --seed 0 --restorer $c --train-input unrestored --test-input restored --out results
done
# (b) mates-only gallery (4,443 images), all seeds of every scenario + zero-shot
run 04_nodis_S0_none python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions/probe__none --gallery-dir conditions/gallery__none --scenario S0_pretrained --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input unrestored --out results_nodis --exclude-distractors
run 04_nodis_S0_gf python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions/probe__$GF --gallery-dir conditions/gallery__$GF --scenario S0_pretrained --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input restored --out results_nodis --exclude-distractors
for cfg in configs/S?_lr*.yaml; do
  name=$(basename "$cfg" .yaml); lr=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['lr_backbone'])")
  tc=$(python -c "import yaml;c=yaml.safe_load(open('$cfg'))['train_condition'];print('restored' if c.startswith('restored') else 'unrestored')")
  for s in 0 1 2 3 4; do
    run 04_nodis_${name}_s${s}_u python 04_eval_identification.py --checkpoint runs/$name/seed$s/best.pth --backbone r50 --probe-dir conditions/probe__none --gallery-dir conditions/gallery__none --scenario $name --seed $s --lr $lr --restorer gfpgan_v1.4 --train-input $tc --test-input unrestored --out results_nodis --exclude-distractors
    run 04_nodis_${name}_s${s}_r python 04_eval_identification.py --checkpoint runs/$name/seed$s/best.pth --backbone r50 --probe-dir conditions/probe__$GF --gallery-dir conditions/gallery__$GF --scenario $name --seed $s --lr $lr --restorer gfpgan_v1.4 --train-input $tc --test-input restored --out results_nodis --exclude-distractors
  done
done
run 05_stats_nodis python 05_stats_tests.py --results results_nodis/results.csv --per-probe results_nodis/per_probe --out results_nodis/stats
log "EXTRA FINISHED"
