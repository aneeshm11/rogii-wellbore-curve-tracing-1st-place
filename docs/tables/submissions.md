# All 50 submissions

Scores are Curve-PQ. *Held-out* = official metric on the 415 labelled wells of batch 12, plain mean / re-weighted to the test set's mix of scan types. Public = 300 test wells, private = 700. † = the fusion before strokes, all scan types from the adapted members (the stroke frame was not measured for these files). ‡ = without the repeated-track fix, which adds about 0.12-0.17 points on the held-out wells. ≈ = derived from the recorded difference. The same table with checksums is [`submissions/index.csv`](../../submissions/index.csv); the files are on Hugging Face under `submissions/`.

| # | UTC | File | Held-out plain / rew. | Public | Private | Raw GB | What changed | Reading |
|---|---|---|---|---|---|---|---|---|
| 1 | 12-04 11:31 | `s01 raw` | 0.8808 / 0.8711 | 0.8718 | 0.8796 | 1.50 | First model (`a01r_s1024`, 12,000 steps), first-stage scores only, threshold 0.6 | Calibration point. The held-out score re-weighted to the test's scan types predicts the board to 0.001 |
| 2 | 12-04 11:31 | `s01 + stage 2` | 0.8900 / 0.8777 | 0.8779 | 0.8896 | 1.37 | Same predictions, keep / drop decided by a LightGBM second stage | The second stage transfers: +0.6 public, +1.0 private |
| 3 | 12-04 17:50 | `s03` | 0.9026 / 0.8920 | 0.8913 | 0.9003 | 1.33 | `c01_r3`: 29,500 steps, zone head, scale augmentation, no merging of coincident targets; better cross-window linking | Longer training is the lever of day 1 |
| 4 | 12-04 21:18 | `s04` | 0.9077 / 0.8970 | 0.8952 | 0.9055 | 1.33 | Consensus merge of `c03_long`@16k and the self-trained `c02_st` | Merging only pays between equally strong models |
| 5 | 12-04 22:52 | `s05` | 0.9094 / 0.8981 | 0.8957 | 0.9068 | 1.35 | Merge of `c03_long` (final) and `c04_st` (second generation of self-training) | Small step, as announced; 8th at the end of day 1 |
| 6 | 12-06 16:58 | `s06` | 0.9107 / 0.8994 | 0.8969 | 0.9075 | 2.08 | Decoder: runs two cells wide are swept too (`wide` 3) | A pure geometry change transfers one to one |
| 7 | 12-06 22:38 | `s08` | - / - | 0.8970 | 0.9069 | 2.11 | `c04_st` replaced by `c09_all`, which also saw the held-out batch | No effect: 7.6 % more labels are not a lever; batch 12 stays held out |
| 8 | 12-07 04:00 | `s10_reg` | 0.9124 / 0.9012 | 0.8983 | 0.9093 | 2.08 | Registration of the traced lines corrected (integer version) | The decoder had been half a cell off since day 1 |
| 9 | 12-07 05:54 | `s11_reg_float` | 0.9128 / 0.9017 | 0.8990 | 0.9100 | 2.76 | Same with one-decimal coordinates | Whole registration fix: +0.21 public, +0.25 private |
| 10 | 12-07 17:12 | `s14_d10_fill` | 0.9159 / 0.9043 | 0.9017 | 0.9128 | 2.91 | `d10_cst`: a single model after 15,000 steps on labelled + pseudo-labelled wells | Long self-training is the first real step in days (+0.27) |
| 11 | 12-07 21:29 | `s16_fuse3` | 0.9166 / 0.9057 | 0.9049 | 0.9139 | 2.93 | Late fusion of three long self-trained models | 3rd place |
| 12 | 12-08 02:06 | `s17_fuse5` | 0.9167 / 0.9058 | 0.9049 | 0.9143 | 2.93 | Two more members | Fusion is saturated at three to five members |
| 13 | 12-08 04:04 | `s22_fuse5rh` | 0.9174 / 0.9068 | 0.9053 | 0.9145 | 2.82 | Bundles of the first member traced by a zoomed specialist (`r51_rib`) | Bundles are worth 0.3 points in total, not 1 |
| 14 | 12-08 06:26 | `s23_fuse5t` | 0.9187 / 0.9078 | 0.9065 | 0.9152 | 2.82 | Bundles traced one ink colour at a time (`r53_ribc`), geometry transplanted into the base candidates | 2nd place; the base method of everything that follows |
| 15 | 12-08 08:30 | `s24_fuse5g` | 0.9193 / 0.9080 | 0.9070 | 0.9147 | 2.82 | One member replaced by its twin trained with hard wells (`g31_cst`) | Best file for four days; still used for the 1-bit scans of the final file |
| 16 | 12-08 08:41 | `s25_fuse5g2` | 0.9192 / 0.9078 | 0.9067 | 0.9147 | 2.82 | The same member at double weight | No dose response |
| 17 | 12-11 10:36 | `s26_g_k2aw` | 0.9223 / 0.9116 | error | error | 16.17 | First file that re-draws reliable sideways stretches (K 2) | 16.2 GB raw: the scorer ran out of memory |
| 18 | 12-11 11:16 | `s29_g_wW15` | 0.9222 / 0.9115 | 0.9092 | 0.9177 | 6.22 | Byte-efficient strokes on the widest rows, K 1.5 | Precision counts every submitted point: +0.2 public, +0.3 private |
| 19 | 12-11 11:46 | `s30_g_wW15_j256g8` | 0.9226 / 0.9121 | 0.9103 | 0.9182 | 6.24 | + joins up to 256 px and gaps up to 8 rows | Joins pay once precision is cheap |
| 20 | 12-11 11:59 | `s31_g_K3j256` | 0.9234 / 0.9130 | 0.9110 | 0.9190 | 9.01 | K 3, 400-point dots | 9 GB raw is accepted |
| 21 | 12-11 13:00 | `s32_g_WAg10K38` | 0.9237 / 0.9136 | 0.9113 | 0.9182 | 9.06 | Weight-aware strokes: more in short wells | A well counts once, however short it is |
| 22 | 12-11 20:05 | `s33_g_WA37j512` | 0.9245 / 0.9142 | 0.9106 | 0.9188 | 8.92 | Joins up to 512 px | Held-out better, public worse, **private better (+0.06)** |
| 23 | 12-12 13:33 | `s42_tf3_permode` | 0.9186† / 0.9060† | 0.9113 | 0.9188 | 8.72 | Three members adapted to the test images; 1-bit scans stay with `s24` | Start of the test adaptation |
| 24 | 12-13 03:27 | `s43_tf5_pm_j512` | 0.9190† / 0.9064† | 0.9116 | 0.9190 | 8.73 | Five adapted members, 1-bit from `s24`, joins 512 |  |
| 25 | 12-13 03:28 | `s43_tf5_pm_j256` | 0.9190† / 0.9064† | 0.9118 | 0.9184 | 8.77 | Same with joins 256, K 3.5 |  |
| 26 | 12-13 03:29 | `s43_tf5_full_j512` | 0.9190† / 0.9064† | 0.9101 | 0.9182 | 8.71 | All scan types from the adapted members | Adaptation costs 1-bit scans (public -0.15, private -0.08 against file 24) |
| 27 | 12-13 03:29 | `s44_tf5_full_K37` | 0.9190† / 0.9064† | 0.9102 | 0.9183 | 9.54 | Larger stroke budget (9.5 GB) | Size probe: accepted |
| 28 | 12-13 03:30 | `s45_d11h_d10t_d12t_full` | 0.9186† / 0.9060† | 0.9101 | 0.9183 | 9.54 | Three adapted members, all scan types |  |
| 29 | 12-14 00:00 | `s50_d10u_pm_j256` | 0.9162† / 0.9025† | 0.9101 | 0.9179 | 8.95 | One member with a second round of adaptation | A second round hurts |
| 30 | 12-14 00:00 | `s46_tf5_pm_j256_K42` | 0.9190† / 0.9064† | 0.9120 | 0.9186 | 10.45 | File 25 with K 4.2 | 10.5 GB raw is accepted |
| 31 | 12-14 00:00 | `s52a_1_pm_j256` | 0.9234 / 0.9140 | 0.9128 | 0.9182 | 8.76 | Round-1 five + a replicate of `d10t` (`d10x`) | 1st on the public board for four days; private shows that part of it was luck |
| 32 | 12-14 00:00 | `s53a_1_pm_j256` | 0.9179† / 0.9056† | 0.9121 | 0.9181 | 8.77 | Round-1 five + `d10y` (labels of the adapted fusion) |  |
| 33 | 12-14 00:29 | `s52a_3_pm_j256` | 0.9177† / 0.9056† | 0.9119 | 0.9184 | 8.75 | Round-1 five + three replicates | Member changes move the board by +-0.1 point = noise |
| 34 | 12-15 00:00 | `s52_x5_pm_j256` | 0.9172† / 0.9043† | 0.9119 | 0.9177 | 8.73 | The five replicates alone (new seeds) | Round 1 reproduces |
| 35 | 12-15 00:00 | `s52a_5_pm_j256_K42` | 0.9179† / 0.9054† | 0.9123 | 0.9190 | 10.42 | Ten members, K 4.2 |  |
| 36 | 12-15 00:00 | `s54_z5_pm_j256` | 0.9150† / 0.9022† | 0.9090 | 0.9168 | 8.96 | Adaptation aimed at unfamiliar layouts (x4) | Clearly worse on all three: weak labels reinforced |
| 37 | 12-15 01:24 | `s56_g5_pm_j256` | 0.9194† / 0.9065† | 0.9112 | 0.9196 | 8.73 | Half dose of adaptation (4,000 steps) | Best on held-out, low on public, **best private file of this batch** |
| 38 | 12-15 01:25 | `s56a_5_pm_j256_K42` | 0.9198† / 0.9070† | 0.9118 | 0.9187 | 10.43 | Round-1 five + the half-dose chain, K 4.2 |  |
| 39 | 12-16 00:05 | `s52a1 (notebook)` | 0.9234 / 0.9140 | 0.9128 | 0.9182 | 8.76 | File 31 rebuilt from the packaged notebook | Byte-identical: reproducibility proven |
| 40 | 12-16 00:05 | `s52a1 without strokes (notebook)` | 0.9187 / 0.9080 | 0.9078 | 0.9138 | 2.91 | Same models, standard decoder | Isolates the strokes: +0.50 public, +0.44 private |
| 41 | 12-19 13:56 | `s52a_1_pm_j256_rf` | 0.9241 / 0.9145 | 0.9126 | 0.9191 | 8.78 | Repair of 24 scans that show the same track side by side | Public -0.02, **private +0.09** |
| 42 | 12-19 14:16 | `s52a_1_pm_j256_rf5` | 0.9242 / 0.9146 | 0.9124 | 0.9191 | 8.78 | Same, copies kept 30 px inside their own track |  |
| 43 | 12-19 17:48 | `s52a_1_pm_j256_sc5g` | 0.9246 / - | 0.9131 | 0.9184 | 8.79 | Five of these scans predicted again on an image with a single copy |  |
| 44 | 12-19 21:22 | `s70_cb335` | 0.9261 / 0.9163 | 0.9137 | 0.9213 | 8.99 | Single-copy run for all 24 scans; strokes only where 12 models agree |  |
| 45 | 12-19 22:04 | `s71b_rk` | ≈0.9265 / ≈0.9175 | 0.9154 | 0.9227 | 8.93 | Rows for strokes chosen by a learned ranker |  |
| 46 | 12-20 00:00 | `s75_th` | 0.9288‡ / 0.9199‡ | 0.9167 | 0.9246 | 10.19 | + learned fill, learned joins, strokes along smooth curves | 3rd place |
| 47 | 12-20 00:49 | `s80_strip` | 0.9306‡ / 0.9212‡ | 0.9172 | 0.9251 | 10.18 | + track edges that touch a neighbouring annotated zone are left out |  |
| 48 | 12-20 02:37 | `s82_nostroke` | 0.9232 / 0.9113 | 0.9071 | 0.9160 | 2.94 | Current method with the standard decoder | Isolates the rest of the method |
| 49 | 12-20 07:25 | `s84_x09` | 0.9334 / 0.9234 | 0.9192 | 0.9265 | 14.18 | + split track edges, selector trained on 1,499 unseen wells, K 8.5 | **1st public** |
| 50 | 12-20 15:55 | `s96_pool` | 0.9338 / 0.9236 | 0.9204 | 0.9283 | 14.20 | + one keep / drop model trained on ~4,000 labelled wells of all batches | **1st public and 1st private: final file** |
