# All training runs

One line per run that was trained (test snippets of a few steps are left out). `Steps` = done / planned. `Last validation` = total loss / class loss / tolerant F on the in-training validation batches; these are only comparable inside one family of runs. The full configuration and the training log of every run are in [`runs/<name>/`](../../runs). Weights of the 24 models of the final method (and their start point) are on Hugging Face under `models/`; weights of the other runs were deleted during the competition, but each can be trained again from its configuration.

| Run | Started from | Steps | lr | Seed | Pseudo-labels | Differences to the standard recipe | Last validation | Purpose and outcome |
|---|---|---|---|---|---|---|---|---|
| `a01_s1024` | ImageNet weights | 196 / 14,000 | 0.0002 | 0 | - |  | - | First start of the baseline, restarted after 200 steps as `a01r_s1024` (a watchdog thread cost 19 % of the speed) |
| `a02_s1664` | ImageNet weights | 213 / 14,000 | 0.0002 | 0 | - | crop_h=1664 | - | First start of the full-window variant, restarted as `a02r_s1664` |
| `a01r_s1024` | ImageNet weights | 14,000 / 14,000 | 0.0002 | 0 | - |  | 5.633 / 0.456 / 0.946 | **Baseline of the design** (1,024-row crops). Submissions 1 and 2. Its checkpoint at step 5,500 is the root of the whole lineage |
| `a02r_s1664` | ImageNet weights | 2,847 / 14,000 | 0.0002 | 0 | - | crop_h=1664 | 8.076 / 0.839 / 0.898 | Crops as tall as the metric window: not better at equal steps (0.757 against 0.775), stopped |
| `b01_r2` | a01r_s1024@ema_002000 | 286 / 30,000 | 0.0002 | 1 | - | p_scale=0.5; scale=[0.8, 1.25]; dup_f=0.95 | - | Restarted immediately as `b02_r2` |
| `b02_r2` | ImageNet weights | 2,888 / 30,000 | 0.0002 | 1 | - | p_scale=0.5; scale=[0.8, 1.25]; dup_f=0.95 | 6.832 / 0.647 / 0.919 | Coincident curves merged into one target with a count: separate targets handle them better, design rejected |
| `c01_r3` | rogii@a01r_init_r3 | 24,000 / 24,000 | 0.0002 | 2 | - |  | 5.263 / 0.416 / 0.955 | **Lineage.** Zone head, scale augmentation, every curve its own target. Submission 3 |
| `d01_ft_band` | a01r_s1024 | 50 / 3,000 | 5e-05 | 3 | - | p_scale=0.5; band=1 | - | Tolerance-band mask loss: out of memory at step 50, not repeated |
| `c03_long` | c01_r3 | 22,000 / 22,000 | 0.00015 | 6 | - |  | 5.124 / 0.386 / 0.967 | **Lineage.** Plain continuation; the "more steps" lever flattens |
| `c02_st` | c01_r3 | 8,000 / 8,000 | 0.0001 | 5 | current |  | 5.306 / 0.411 / 0.962 | First self-training: raw score up, full pipeline unchanged; still a useful merge partner (submission 4) |
| `c04_st` | c03_long | 2,400 / 2,400 | 6e-05 | 7 | s04m_h06_l02 |  | - | **Lineage.** 2,400 self-training steps on second-generation labels (submissions 5 to 9) |
| `g01_noaug` | c03_long | 3,000 / 3,000 | 0.0001 | 21 | - |  | 5.008 / 0.415 / 0.966 | Without flips and channel permutation: no gain, augmentation is not the problem |
| `x01_f0` | a01r_s1024@ema_012000 | 9,157 / 18,000 | 0.0002 | 10 | - |  | 5.551 / 0.460 / 0.947 | Cross-fitting with half of the wells: the class head does not improve -> **labelled wells, not steps, limit the decisions** |
| `c05_st` | c03_long | 3,000 / 3,000 | 6e-05 | 8 | s06_carve | pseudo_min_clean=0.2 | 5.157 / 0.364 / 0.966 | **Lineage.** Third generation with "carved" labels (hard windows keep their certain tracks) |
| `c07_sc` | c03_long | 4,000 / 4,000 | 0.0001 | 51 | - | p_scale=0.7; scale=[0.45, 1.25] | 5.167 / 0.397 / 0.966 | Wide scale augmentation (0.45-1.25): neutral, the resolution hypothesis is wrong |
| `c08_scbw` | c03_long | 4,000 / 4,000 | 0.0001 | 51 | - | p_gray=0.15; p_bw=0.25; p_scale=0.7; scale=[0.45, 1.25] | 5.138 / 0.381 / 0.965 | + heavy 1-bit / gray rendering: moves accuracy from familiar to unfamiliar layouts, no net gain |
| `c06_mp` | c03_long | 4,000 / 4,000 | 0.0001 | 51 | - |  | 4.970 / 0.357 / 0.970 | Mask-piloted queries: neutral |
| `c09_all` | c03_long | 3,000 / 3,000 | 6e-05 | 8 | s06_carve_test | boost_part={'b12': 3}; pseudo_min_clean=0.2 | - | With the held-out batch in training: no effect on the board (submission 7) |
| `e01_cnb` | ImageNet weights | 36,000 / 36,000 | 0.0002 | 4 | - | backbone=convnext_base.fb_in22k_ft_in1k_384 | 5.667 / 0.467 / 0.956 | Larger, independent backbone (ConvNeXt-B): 1.3 points weaker, no gain in any fusion |
| `i01_s77` | ImageNet weights | 27,996 / 30,000 | 0.0002 | 77 | - |  | 5.300 / 0.434 / 0.955 | Independent ConvNeXt-S from ImageNet weights: as strong as `c01_r3`, adds nothing to the fusion |
| `i02_cnb5` | ImageNet weights | 2,451 / 30,000 | 0.0002 | 5 | - | backbone=convnext_base.fb_in22k_ft_in1k_384 | - | Second ConvNeXt-B, stopped after the first one closed the question |
| `c10_long` | c03_long | 24,000 / 24,000 | 0.00015 | 10 | - |  | 5.160 / 0.417 / 0.966 | **Lineage.** Third supervised cycle: +0.1, inside the noise |
| `d10_cst` | c04_st | 15,000 / 15,000 | 0.0001 | 20 | s11_h06_l02 |  | 5.106 / 0.369 / 0.967 | **Fusion member (geometry).** 15,000 steps on labelled + pseudo-labelled wells: the first real step after days (+0.40 held-out, +0.27 public) |
| `c12_long` | c10_long | 9,947 / 24,000 | 0.00015 | 12 | - |  | 5.138 / 0.383 / 0.966 | **Lineage.** Fourth cycle, stopped at step 9,947 because cycles no longer pay; parent of `e22_cst` |
| `c11_st` | c10_long | 2,400 / 2,400 | 6e-05 | 11 | s11_h06_l02 |  | - | **Lineage.** Self-training on top of it |
| `t31_st` | c03_long | 1,333 / 2,400 | 6e-05 | 31 | s12_h06_l02 |  | - | Short self-training twin, stopped in favour of the long recipe |
| `d12_cst` | d10_cst | 13,000 / 13,000 | 0.0001 | 22 | s13_h06_l02 |  | 5.200 / 0.372 / 0.966 | Second round on top of `d10_cst`: no further gain alone, useful in the fusion |
| `d11_cst` | c11_st | 13,000 / 13,000 | 0.0001 | 21 | s13_h06_l02 |  | 5.124 / 0.340 / 0.966 | **Fusion member.** Same recipe from another parent: reproduces the gain |
| `e21_cst` | c05_st | 13,000 / 13,000 | 0.0001 | 31 | s14_h06_l02 |  | 5.202 / 0.377 / 0.967 | Long recipe with labels of the three-model fusion; replaced by `g31_cst` |
| `e22_cst` | c12_long | 13,000 / 13,000 | 0.0001 | 32 | s14_h06_l02 |  | 5.122 / 0.359 / 0.968 | **Fusion member** from `c12_long` |
| `g31_cst` | c05_st | 13,000 / 13,000 | 0.0001 | 31 | s14_carve | pseudo_min_clean=0.2 | 5.188 / 0.357 / 0.966 | **Fusion member**: paired twin of `e21_cst` with the hard wells in the pseudo-labels |
| `r51_rib` | d10_cst | 5,000 / 5,000 | 0.0001 | 51 | - | bundle crops, zoom 3 | 6.577 / 0.407 / 0.932 | **Bundle specialist**: crops around bundles, stretched 3x sideways |
| `r53_ribc` | r51_rib | 5,000 / 5,000 | 0.0001 | 53 | - | bundle crops, zoom 3, one ink colour at a time | 6.675 / 0.533 / 0.939 | **Bundle specialist, one ink colour at a time** |
| `hf_r0` | ImageNet weights | 30,000 / 30,000 | 0.0002 | 101 | - | excluded wells: hf925_ids.parquet | 5.404 / 0.434 / 0.953 | **Ruler for unseen layouts**: trained without 925 wells of 184 layout families |
| `hf_r1` | ImageNet weights | 30,000 / 30,000 | 0.0002 | 101 | - | p_gray=0.12; p_bw=0.15; p_scan=0.35; excluded wells: hf925_ids.parquet | 5.463 / 0.462 / 0.953 | Ruler arm: scan rendering augmentation. Not significant |
| `hf_sth_oom_1211` | hf_r0 | 2,473 / 13,000 | 0.0001 | 111 | yd_plushard | pseudo_min_clean=0.2; excluded wells: hf925_ids.parquet | - | Aborted by a memory error, repeated as `hf_sth` |
| `hf_stp_fail_1211` | hf_r0 | 0 / 13,000 | 0.0001 | 111 | yd_plus | excluded wells: hf925_ids.parquet | - | Aborted at the start, repeated as `hf_stp` |
| `hf_sth2` | hf_r0 | 13,000 / 13,000 | 0.0001 | 112 | yd_plushard | pseudo_min_clean=0.2; excluded wells: hf925_ids.parquet | 5.592 / 0.428 / 0.954 | The same with seed 112: **0.65 points apart from seed 111** -> single-seed comparisons are worthless below 0.7 points |
| `hf_bp` | hf_r0 | 13,000 / 13,000 | 0.0001 | 111 | yd_plushard | mode_boost={'bw': 4.0, 'pal': 4.0}; pseudo_min_clean=0.2; excluded wells: hf925_ids.parquet | 5.720 / 0.437 / 0.954 | Ruler arm: 1-bit and palette scans drawn 4x as often. No gain |
| `hf_stm_oom_1211` | hf_r0 | 396 / 13,000 | 0.0001 | 111 | yd_minus | excluded wells: hf925_ids.parquet | - | Aborted by a memory error, repeated as `hf_stm` |
| `d12s` | d12_cst | 13,000 / 13,000 | 0.0001 | 62 | s24_carve | mode_boost={'bw': 4.0, 'pal': 4.0}; pseudo_min_clean=0.2 | 5.354 / 0.406 / 0.966 | Production member with 1-bit / palette boost: flat |
| `hf_dash` | hf_r0 | 13,000 / 13,000 | 0.0001 | 111 | yd_plushard | p_dash=0.15; pseudo_min_clean=0.2; excluded wells: hf925_ids.parquet | 5.649 / 0.451 / 0.955 | Ruler arm: artificial dashes. Inside the seed noise |
| `d11h` | d11_cst | 8,000 / 8,000 | 0.0001 | 51 | s24_carve | pseudo_min_clean=0.2 | 5.155 / 0.356 / 0.966 | **Final method.** `d11_cst` + 8,000 steps with hard wells |
| `d10t` | d10_cst | 8,000 / 8,000 | 0.0001 | 70 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.271 / 0.347 / 0.965 | **Final method (geometry member).** 8,000 steps, test images drawn twice as often |
| `d12t` | d12_cst | 8,000 / 8,000 | 0.0001 | 72 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.331 / 0.379 / 0.966 | **Final method.** Same recipe |
| `e22t` | e22_cst | 8,000 / 8,000 | 0.0001 | 74 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.275 / 0.374 / 0.966 | **Final method.** Same recipe |
| `g31t` | g31_cst | 8,000 / 8,000 | 0.0001 | 73 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.354 / 0.394 / 0.966 | **Final method.** Same recipe |
| `hf_stp` | hf_r0 | 13,000 / 13,000 | 0.0001 | 111 | yd_plus | excluded wells: hf925_ids.parquet | 5.559 / 0.435 / 0.955 | Ruler arm: plain labels, unseen layouts included |
| `hf_sth` | hf_r0 | 13,000 / 13,000 | 0.0001 | 111 | yd_plushard | pseudo_min_clean=0.2; excluded wells: hf925_ids.parquet | 5.671 / 0.441 / 0.952 | Ruler arm: self-training with hard wells, seed 111 |
| `hf_stm` | hf_r0 | 13,000 / 13,000 | 0.0001 | 111 | yd_minus | excluded wells: hf925_ids.parquet | 5.559 / 0.460 / 0.955 | Ruler arm: plain labels, unseen layouts left out |
| `d10u` | d10t | 6,000 / 6,000 | 0.0001 | 90 | s40_carve_pm | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.398 / 0.381 / 0.966 | Second round of test adaptation: worse on both boards |
| `d12u_stopped_1213` | d12t | 2,050 / 6,000 | 0.0001 | 92 | s40_carve_pm | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | - | Second round, stopped |
| `d10x` | d10_cst | 8,000 / 8,000 | 0.0001 | 110 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.300 / 0.360 / 0.967 | **Final method.** Replicate of `d10t` with a new seed |
| `d10y` | d10_cst | 8,000 / 8,000 | 0.0001 | 120 | s40_carve_pm | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.364 / 0.369 / 0.967 | One round on the labels of the adapted fusion: no difference |
| `d12x` | d12_cst | 8,000 / 8,000 | 0.0001 | 112 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.334 / 0.386 / 0.966 | Replicate of `d12t` |
| `d11x` | d11_cst | 8,000 / 8,000 | 0.0001 | 111 | s24_carve | pseudo_min_clean=0.2 | 5.100 / 0.337 / 0.967 | Replicate of `d11h` |
| `e22x` | e22_cst | 8,000 / 8,000 | 0.0001 | 114 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.364 / 0.409 / 0.967 | Replicate of `e22t` |
| `g31x` | g31_cst | 8,000 / 8,000 | 0.0001 | 113 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.325 / 0.366 / 0.966 | Replicate of `g31t` |
| `d10z` | d10_cst | 8,000 / 8,000 | 0.0001 | 130 | s40_carve_pmu | boost_part={'ptest_u': 4.0, 'ptest': 1.2}; pseudo_min_clean=0.2 | 5.373 / 0.379 / 0.965 | Adaptation aimed at unfamiliar layouts (x4): worse |
| `d12z` | d12_cst | 8,000 / 8,000 | 0.0001 | 132 | s40_carve_pmu | boost_part={'ptest_u': 4.0, 'ptest': 1.2}; pseudo_min_clean=0.2 | 5.330 / 0.348 / 0.967 | Same chain |
| `d11z` | d11_cst | 8,000 / 8,000 | 0.0001 | 131 | s40_carve_pmu | boost_part={'ptest_u': 4.0, 'ptest': 1.2}; pseudo_min_clean=0.2 | 5.321 / 0.370 / 0.966 | Same chain |
| `d10g` | d10_cst | 4,000 / 4,000 | 0.0001 | 140 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.378 / 0.391 / 0.965 | Half dose (4,000 steps): best held-out fusion and best private file of its batch, low public score |
| `e22z` | e22_cst | 8,000 / 8,000 | 0.0001 | 134 | s40_carve_pmu | boost_part={'ptest_u': 4.0, 'ptest': 1.2}; pseudo_min_clean=0.2 | 5.318 / 0.369 / 0.967 | Same chain |
| `d12g` | d12_cst | 4,000 / 4,000 | 0.0001 | 142 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.311 / 0.358 / 0.965 | Same chain |
| `d11g` | d11_cst | 4,000 / 4,000 | 0.0001 | 141 | s24_carve | pseudo_min_clean=0.2 | 5.133 / 0.334 / 0.966 | Same chain |
| `g31z` | g31_cst | 8,000 / 8,000 | 0.0001 | 133 | s40_carve_pmu | boost_part={'ptest_u': 4.0, 'ptest': 1.2}; pseudo_min_clean=0.2 | 5.406 / 0.395 / 0.967 | Same chain |
| `e22g` | e22_cst | 4,000 / 4,000 | 0.0001 | 144 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.266 / 0.356 / 0.966 | Same chain |
| `d10k` | d10_cst | 4,000 / 4,000 | 0.0001 | 160 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.362 / 0.400 / 0.966 | Half dose, second seed: behaves like a full-dose replicate |
| `g31g` | g31_cst | 4,000 / 4,000 | 0.0001 | 143 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.270 / 0.362 / 0.967 | Same chain |
| `d12k` | d12_cst | 4,000 / 4,000 | 0.0001 | 162 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.340 / 0.386 / 0.967 | Same chain, stopped |
| `d10q` | d10_cst | 2,000 / 2,000 | 0.0001 | 150 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.319 / 0.394 / 0.966 | Quarter dose, stopped after the board readings |
| `d10m` | d10_cst | 8,000 / 8,000 | 0.0001 | 170 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.296 / 0.373 / 0.967 | Further replicate for seed averaging, not used |
| `d10n` | d10_cst | 8,000 / 8,000 | 0.0001 | 180 | s24_carve_t | boost_part={'ptest': 2.0}; pseudo_min_clean=0.2 | 5.240 / 0.343 / 0.965 | Further replicate for seed averaging, not used |
| `i02_s201` | ImageNet weights | 30,000 / 30,000 | 0.0002 | 201 | s24_carve | pseudo_min_clean=0.2 | 5.301 / 0.356 / 0.962 | **Final method** as an additional source of paths: independent model, trained from ImageNet weights with pseudo-labels. As a fusion member it adds nothing |
| `x09_s301` | ImageNet weights | 16,000 / 16,000 | 0.0002 | 301 | s24_carve | p_dash=0.15; pseudo_min_clean=0.2; excluded wells: ex_b09_b11.parquet | 5.658 / 0.414 / 0.955 | **Final method (helper model)**: never saw batches 9 to 11 -> 1,499 unseen labelled wells for the learned decisions |
| `x06_s302` | ImageNet weights | 16,000 / 16,000 | 0.0002 | 302 | s24_carve | p_dash=0.15; pseudo_min_clean=0.2; excluded wells: ex_b06_b08.parquet | 5.734 / 0.421 / 0.952 | **Final method (helper model)**: never saw batches 6 to 8 |
| `x03_s303` | ImageNet weights | 9,000 / 9,000 | 0.0002 | 303 | s24_carve | p_dash=0.15; pseudo_min_clean=0.2; excluded wells: ex_b01_b05r.parquet | 6.074 / 0.457 / 0.944 | **Final method (helper model)**: never saw 900 wells of batches 1 to 5 (1-bit, palette, rare layouts) |
| `i03_s202` | ImageNet weights | 6,084 / 30,000 | 0.0002 | 202 | s24_carve | p_dash=0.15; pseudo_min_clean=0.2 | 6.285 / 0.513 / 0.938 | Same with artificial dashes, stopped at 6,000 steps |
| `x04_s304` | ImageNet weights | 3,100 / 8,000 | 0.0002 | 304 | s24_carve | p_dash=0.15; pseudo_min_clean=0.2; excluded wells: ex_b01_b05s.parquet | - | Fourth helper model, stopped: the learning curve is flat for ordinary wells |
