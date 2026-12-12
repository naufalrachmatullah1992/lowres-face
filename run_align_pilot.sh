#!/usr/bin/env bash
# Pilot: landmark-aligned probe + gallery_match, zero-shot ArcFace, none vs GFP-GAN (mates-only gallery)
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
W=models/ms1mv3_arcface_r50_fp16.pth
python 02b_align_restore.py --index splits/probe.csv splits/gallery_match.csv --restorer none --out conditions_lmk > logs/02b_pilot_none.log 2>&1 || exit 1
python 02b_align_restore.py --index splits/probe.csv splits/gallery_match.csv --restorer gfpgan --weights models/GFPGANv1.4.pth --gfpgan-version 1.4 --fidelity-weight 0.5 --out conditions_lmk > logs/02b_pilot_gfpgan.log 2>&1 || exit 1
python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions_lmk/probe__none --gallery-dir conditions_lmk/gallery_match__none --scenario S0_pretrained_lmk --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input unrestored --out results_lmk_pilot > logs/04_pilot_none.log 2>&1
python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions_lmk/probe__gfpgan_v1.4_w0.5 --gallery-dir conditions_lmk/gallery_match__gfpgan_v1.4_w0.5 --scenario S0_pretrained_lmk --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input restored --out results_lmk_pilot > logs/04_pilot_gfpgan.log 2>&1
echo PILOT_DONE
