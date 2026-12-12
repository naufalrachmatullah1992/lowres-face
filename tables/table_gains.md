| scenario | lr | restorer | train_input | delta_rank1 | delta_rank20 | delta_rank50 | ci_lo_r1 | ci_hi_r1 | ttest_p_holm_r1 | stable_r1 | ci_lo_r20 | ci_hi_r20 | ttest_p_holm_r20 | stable_r20 | ci_lo_r50 | ci_hi_r50 | ttest_p_holm_r50 | stable_r50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_lr0.6 | 0.6 | gfpgan_v1.4 | unrestored | -1.014 | -0.848 | -0.719 | -1.534 | -0.493 | 0.04 | True | -1.232 | -0.463 | 0.032 | True | -0.891 | -0.547 | 0.003 | True |
| S2_lr0.06 | 0.06 | gfpgan_v1.4 | unrestored | -2.538 | -2.017 | -2.033 | -4.218 | -0.857 | 0.083 | True | -3.444 | -0.59 | 0.12 | True | -3.171 | -0.895 | 0.069 | True |
| S3_lr0.006 | 0.006 | gfpgan_v1.4 | unrestored | -1.588 | -1.524 | -1.443 | -2.693 | -0.483 | 0.083 | True | -2.401 | -0.646 | 0.068 | True | -3.097 | 0.211 | 0.397 | False |
| S3_lr0.006_codeformer_w0.5 | 0.006 | codeformer_w0.5 | unrestored | -0.939 | -0.542 | -0.606 | -1.259 | -0.619 | 0.012 | True | -1.522 | 0.438 | 0.998 | False | -1.703 | 0.491 | 0.799 | False |
| S3_lr0.006_realesrgan | 0.006 | realesrgan | unrestored | -0.842 | -0.724 | -0.671 | -1.406 | -0.279 | 0.083 | True | -1.245 | -0.204 | 0.12 | True | -1.058 | -0.283 | 0.069 | True |
| S4_lr0.6 | 0.6 | gfpgan_v1.4 | restored | -0.617 | -0.343 | -0.397 | -1.258 | 0.024 | 0.159 | False | -1.396 | 0.709 | 1.0 | False | -1.213 | 0.419 | 0.799 | False |
| S5_lr0.06 | 0.06 | gfpgan_v1.4 | restored | -0.059 | 0.354 | 0.746 | -1.383 | 1.265 | 0.907 | False | -1.927 | 2.635 | 1.0 | False | -2.035 | 3.526 | 0.996 | False |
| S6_lr0.006 | 0.006 | gfpgan_v1.4 | restored | -0.735 | -0.59 | -0.783 | -1.485 | 0.015 | 0.159 | False | -1.701 | 0.521 | 0.998 | False | -1.65 | 0.084 | 0.397 | False |
| S7_std | 0.01 | gfpgan_v1.4 | unrestored | -3.439 | -2.296 | -2.377 | -4.475 | -2.402 | 0.008 | True | -3.106 | -1.486 | 0.015 | True | -3.245 | -1.508 | 0.016 | True |
| S7_std_codeformer_w0.5 | 0.01 | codeformer_w0.5 | unrestored | -2.656 | -1.567 | -1.17 | -3.676 | -1.635 | 0.018 | True | -2.2 | -0.933 | 0.024 | True | -2.139 | -0.2 | 0.2 | True |
| S7_std_realesrgan | 0.01 | realesrgan | unrestored | -1.062 | 0.08 | 0.054 | -1.471 | -0.654 | 0.018 | True | -0.202 | 0.363 | 1.0 | False | -0.323 | 0.43 | 0.996 | False |