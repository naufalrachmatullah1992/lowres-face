| scenario | lr | restorer | train_input | test_input | Rank-1 | Rank-20 | Rank-50 | n_seeds |
|---|---|---|---|---|---|---|---|---|
| S0_adaface | nan | none | unrestored | unrestored | 40.72 | 52.92 | 56.52 | 1 |
| S0_adaface_codeformer_w0.5 | nan | codeformer_w0.5 | unrestored | restored | 13.30 | 22.29 | 26.29 | 1 |
| S0_adaface_gfpgan_v1.4_w0.5 | nan | gfpgan_v1.4_w0.5 | unrestored | restored | 10.17 | 16.09 | 20.23 | 1 |
| S0_adaface_realesrgan | nan | realesrgan | unrestored | restored | 28.38 | 40.16 | 44.37 | 1 |
| S0_pretrained | nan | none | unrestored | unrestored | 19.53 | 30.20 | 34.60 | 1 |
| S0_pretrained_codeformer_w0.5 | nan | codeformer_w0.5 | unrestored | restored | 8.02 | 14.22 | 17.03 | 1 |
| S0_pretrained_gfpgan_v1.4_w0.5 | nan | gfpgan_v1.4_w0.5 | unrestored | restored | 8.66 | 14.94 | 17.76 | 1 |
| S0_pretrained_realesrgan | nan | realesrgan | unrestored | restored | 16.15 | 26.50 | 30.36 | 1 |
| S1_lr0.6 | 0.6 | gfpgan_v1.4 | unrestored | restored | 10.65 ± 1.22 | 19.45 ± 3.22 | 23.42 ± 3.88 | 5 |
| S1_lr0.6 | 0.6 | gfpgan_v1.4 | unrestored | unrestored | 11.66 ± 1.50 | 20.30 ± 3.14 | 24.14 ± 3.84 | 5 |
| S2_lr0.06 | 0.06 | gfpgan_v1.4 | unrestored | restored | 31.19 ± 6.51 | 45.48 ± 8.09 | 49.95 ± 8.35 | 5 |
| S2_lr0.06 | 0.06 | gfpgan_v1.4 | unrestored | unrestored | 33.73 ± 7.74 | 47.49 ± 9.13 | 51.98 ± 9.15 | 5 |
| S3_lr0.006 | 0.006 | gfpgan_v1.4 | unrestored | restored | 28.92 ± 6.40 | 40.75 ± 7.85 | 44.94 ± 8.15 | 5 |
| S3_lr0.006 | 0.006 | gfpgan_v1.4 | unrestored | unrestored | 30.51 ± 7.14 | 42.27 ± 8.29 | 46.38 ± 8.57 | 5 |
| S3_lr0.006_codeformer_w0.5 | 0.006 | codeformer_w0.5 | unrestored | restored | 29.57 ± 7.24 | 41.73 ± 9.00 | 45.78 ± 9.31 | 5 |
| S3_lr0.006_codeformer_w0.5 | 0.006 | codeformer_w0.5 | unrestored | unrestored | 30.51 ± 7.14 | 42.27 ± 8.29 | 46.38 ± 8.57 | 5 |
| S3_lr0.006_realesrgan | 0.006 | realesrgan | unrestored | restored | 29.67 ± 6.70 | 41.55 ± 8.15 | 45.71 ± 8.55 | 5 |
| S3_lr0.006_realesrgan | 0.006 | realesrgan | unrestored | unrestored | 30.51 ± 7.14 | 42.27 ± 8.29 | 46.38 ± 8.57 | 5 |
| S4_lr0.6 | 0.6 | gfpgan_v1.4 | restored | restored | 7.68 ± 2.54 | 14.95 ± 2.64 | 18.15 ± 3.08 | 5 |
| S4_lr0.6 | 0.6 | gfpgan_v1.4 | restored | unrestored | 8.30 ± 2.96 | 15.30 ± 3.40 | 18.55 ± 3.64 | 5 |
| S5_lr0.06 | 0.06 | gfpgan_v1.4 | restored | restored | 23.08 ± 5.68 | 35.13 ± 5.61 | 39.86 ± 5.49 | 5 |
| S5_lr0.06 | 0.06 | gfpgan_v1.4 | restored | unrestored | 23.14 ± 4.81 | 34.77 ± 4.05 | 39.11 ± 3.46 | 5 |
| S6_lr0.006 | 0.006 | gfpgan_v1.4 | restored | restored | 19.73 ± 7.89 | 30.39 ± 9.15 | 34.45 ± 9.26 | 5 |
| S6_lr0.006 | 0.006 | gfpgan_v1.4 | restored | unrestored | 20.46 ± 8.03 | 30.98 ± 9.30 | 35.23 ± 9.31 | 5 |
| S7_std | 0.01 | gfpgan_v1.4 | unrestored | restored | 25.21 ± 1.68 | 38.06 ± 1.72 | 42.66 ± 1.49 | 5 |
| S7_std | 0.01 | gfpgan_v1.4 | unrestored | unrestored | 28.65 ± 1.44 | 40.36 ± 1.36 | 45.03 ± 1.23 | 5 |
| S7_std_codeformer_w0.5 | 0.01 | codeformer_w0.5 | unrestored | restored | 25.99 ± 1.98 | 38.79 ± 1.44 | 43.86 ± 1.28 | 5 |
| S7_std_codeformer_w0.5 | 0.01 | codeformer_w0.5 | unrestored | unrestored | 28.65 ± 1.44 | 40.36 ± 1.36 | 45.03 ± 1.23 | 5 |
| S7_std_realesrgan | 0.01 | realesrgan | unrestored | restored | 27.59 ± 1.51 | 40.44 ± 1.27 | 45.09 ± 0.94 | 5 |
| S7_std_realesrgan | 0.01 | realesrgan | unrestored | unrestored | 28.65 ± 1.44 | 40.36 ± 1.36 | 45.03 ± 1.23 | 5 |