#!/usr/bin/env bash
# Alignment test: MTCNN (min_face_size 12) on probe + mates-only gallery, zero-shot ArcFace, mates-only protocol
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
W=models/ms1mv3_arcface_r50_fp16.pth
python 02_preprocess_restore.py --index splits/probe.csv splits/gallery_match.csv --restorer none --align --min-face-size 12 --fallback resize --out conditions_aligned > logs/02_align_none.log 2>&1 || exit 1
python 02_preprocess_restore.py --index splits/probe.csv splits/gallery_match.csv --restorer gfpgan --weights models/GFPGANv1.4.pth --gfpgan-version 1.4 --fidelity-weight 0.5 --align --min-face-size 12 --fallback resize --out conditions_aligned > logs/02_align_gfpgan.log 2>&1 || exit 1
python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions_aligned/probe__none --gallery-dir conditions_aligned/gallery_match__none --scenario S0_pretrained_aligned --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input unrestored --out results_align > logs/04_align_none.log 2>&1
python 04_eval_identification.py --checkpoint $W --backbone r50 --probe-dir conditions_aligned/probe__gfpgan_v1.4_w0.5 --gallery-dir conditions_aligned/gallery_match__gfpgan_v1.4_w0.5 --scenario S0_pretrained_aligned --seed 0 --restorer gfpgan_v1.4 --train-input unrestored --test-input restored --out results_align > logs/04_align_gfpgan.log 2>&1
echo ALIGN_TEST_DONE
