# Best pipeline as of 2026-12-08 (packed before the four-day pause)

Competition `rogii-2-wellbore-curve-tracing`. Everything below is on this machine; paths are absolute or relative to
`/workspace/rogii/work` (`W`). The full history with every measurement is `progress/research_log.md`.

## 1. Where we stand

| # | Date (UTC) | File | Held-out plain / reweighted | Public board |
|---|---|---|---|---|
| 11 | 12-07 21:29 | `subs/s16_fuse3` | 0.9166 / 0.9057 | 0.9049 |
| 12 | 12-08 02:06 | `subs/s17_fuse5` | 0.9167 / 0.9058 | 0.9049 |
| 13 | 12-08 04:04 | `subs/s22_fuse5rh` | 0.9174 / 0.9068 | 0.9053 |
| 14 | 12-08 06:26 | `subs/s23_fuse5t` | 0.9187 / 0.9078 | 0.9065 |
| 15 | 12-08 08:30 | `subs/s24_fuse5g` | 0.9193 / 0.9080 | **0.9070** |
| 16 | 12-08 08:41 | `subs/s25_fuse5g2` | 0.9192 / 0.9078 | 0.9067 |

Held-out = the 415 wells of batch 12, official metric; "reweighted" = re-weighted to the test set's mix of scan modes
(`lib/data.py: TEST_MODE_P`). The board has run 0.001 to 0.0015 below the reweighted number for these fusions.
Board at 08:35 UTC on 12-08: 0.9093, **0.9070 (us, 2nd)**, 0.9061, 0.9050, 0.9047 (360 teams). All five submissions of
12-08 are used. Submission 15 = submission 14 with `e21_cst` replaced by `g31_cst`; submission 16 = submission 15 with
`g31_cst` at weight 2 (member files `pkg/mf_s24_fuse5g.txt`, `pkg/mf_s25_fuse5g2.txt`).

## 2. What the pipeline is

1. **First stage ("CurveFormer")**: timm ConvNeXt-S + Mask2Former-style decoder, 48 queries, masks at stride 2
   (`lib/model.py`, `lib/loss.py`, `lib/train.py`). Per 1,600-row window it emits candidate curves (one interval per mask
   row) with class / quality / zone / end scores (`lib/infer.py` -> one `.npz` per well, the "dump").
2. **Second stage**: LightGBM keep/drop model on 98 features per candidate (`tools/stage2.py`), fitted on the held-out
   wells with 5-fold GroupKFold by well; `n_estimators 800, num_leaves 31, min_child_samples 60`; threshold 0.35.
3. **Late fusion** of several first-stage models (`pkg/fuse_final.sh`): candidates clustered across members, cluster
   score = weighted mean of the members' second-stage scores (a member that did not see a candidate counts 0), geometry
   of the first member. Fill rule: a window without any kept candidate emits its best one (`pkg/fill_table.py`).
4. **Bundles** (three or more curves running within 24 px): regions found from the first member's candidates
   (`bundle/rib_regions.py`), then
   - rgb / rgba wells, regions drawn in a few exact colours: a specialist (`r53_ribc`, 3x sideways zoom) traces the
     region ONE INK COLOUR AT A TIME (`lib/ribbon.py: main_color`); a base candidate that pairs one-to-one with a colour
     strand takes over that strand's geometry and keeps all its own scores ("transplant");
   - palette wells and regions without exact colours: the strands of the unfiltered specialist `r51_rib` replace the base
     candidates of the bundle;
   - 1-bit / gray wells: untouched.
   Tool: `bundle/rib_dump.py` (`TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal`).
   "Hybrid" tables (`bundle/mk_hybrid.py`): wells without any bundle treatment keep the scores of the untouched pipeline.
5. **Decode** (`tools/make_sub.py`, `lib/infer.py`): `DEC = wide 3.0, max_gap 2, max_jump 64, simplify 0.75, sx -0.5,
   sy 0.4`, coordinates with one decimal (`SUB_NDIGITS=1`). Tables are built under the old decoder
   (`DEC_JSON='{"wide":4.0,"sx":0,"sy":0}'`), curves are decoded with the default.

## 3. Models (all `W/runs/<name>/final.pt`, EMA weights are used)

| Model | Started from | Steps | lr | Seed | Pseudo-label set | Role |
|---|---|---|---|---|---|---|
| `c01_r3` | `W/weights/a01r_init_r3.pt` | 24,000 | 2e-4 | 2 | - | lineage |
| `c03_long` | `c01_r3` | 22,000 | 1.5e-4 | 6 | - | lineage |
| `c04_st` | `c03_long` | 2,400 | 6e-5 | 7 | `pseudo/s04m_h06_l02` | lineage |
| `c05_st` | `c03_long` | 3,000 | 6e-5 | 8 | `pseudo/s06_carve` (min clean 0.2) | lineage |
| `c10_long` | `c03_long` | 24,000 | 1.5e-4 | 10 | - | lineage |
| `c11_st` | `c10_long` | 2,400 | 6e-5 | 11 | `pseudo/s11_h06_l02` | lineage |
| `c12_long` | `c10_long` | 24,000 (stopped at 9,947) | 1.5e-4 | 12 | - | lineage |
| **`d10_cst`** | `c04_st` | 15,000 | 1e-4 | 20 | `pseudo/s11_h06_l02` | fusion member 1 (geometry), weight 2 |
| **`d11_cst`** | `c11_st` | 13,000 | 1e-4 | 21 | `pseudo/s13_h06_l02` | fusion member, weight 1 |
| **`d12_cst`** | `d10_cst` | 13,000 | 1e-4 | 22 | `pseudo/s13_h06_l02` | fusion member, weight 1 |
| `e21_cst` | `c05_st` | 13,000 | 1e-4 | 31 | `pseudo/s14_h06_l02` | member of submissions 12-14 |
| **`e22_cst`** | `c12_long` | 13,000 | 1e-4 | 32 | `pseudo/s14_h06_l02` | fusion member, weight 1 |
| **`g31_cst`** | `c05_st` | 13,000 | 1e-4 | 31 | `pseudo/s14_carve` (min clean 0.2: hard wells included) | fusion member from submission 15 on |
| **`r51_rib`** | `d10_cst` | 5,000 | 1e-4 | 51 | - (bundle crops `W/ribbon_table.parquet`, zoom 3) | bundle specialist, unfiltered |
| **`r53_ribc`** | `r51_rib` | 5,000 | 1e-4 | 53 | - (`W/ribbon_table_all.parquet`, `W/strand_colors_all.parquet`, one colour at a time) | bundle specialist, colour by colour |

Every run directory holds its `cfg.json`, a snapshot of the library it ran with (`src/`), `train.log` and `val.jsonl`.
Batch 12 is held out in every run (`val_part b12`). Pseudo-label sets are under `W/pseudo/`.

## 4. Rebuilding the submissions from the weights

GPU jobs run as threads of a GPU host process per card (`bash /workspace/launch.sh <gpu> "gpu-host-<gpu>"`),
CPU jobs through `bash W/cpu.sh <cores<=10> script.py` (pinned cores), detached scripts through
`bash W/tools/runsh.sh <script> <log>`. Scripts of 12-07 / 12-08 are kept in `W/tools/pkg_1208/` (originals in
`/workspace/scratch/pkg/`) and `W/tools/bundle_1208/` (originals in `/workspace/scratch/bundle/`).

1. Dumps of every member on held-out and test wells: plan lines `dump <model> fvall,ftest` for `pkg/gq.sh`
   (-> `runs/<model>/pred_fvall`, `pred_ftest`; a test dump of 1,000 wells takes 35-50 min on one card).
2. Single pipelines (tables, held-out CV, final fit, test scores):
   `PN=<name> MEMBERS="<model>" bash tools/runsh.sh pkg/pipe_genN.sh <log>` with
   `s13s_d10 d10_cst`, `s15s_d11 d11_cst`, `s15s_d12 d12_cst`, `s17s_e21 e21_cst`, `s17s_e22 e22_cst`, `s19s_g31 g31_cst`
   (-> `runs/merged/<name>/{val,test}/cands_s2.parquet`).
3. Bundle regions from the first member: `bundle/rib_regions.py runs/d10_cst/pred_fvall <out> 0.25` (and `pred_ftest`);
   tables used: `tools/bundle_1208/tables/regions_{val,test}_d10*.parquet`.
4. Specialist strands: unfiltered `r51_rib` on the regions (`bundle/rib_chain.sh`, -> `runs/r51_rib/rib/{val,test}`);
   colour pass of `r53_ribc` (`bundle/ribc_chain2.sh` for held-out, `bundle/ribc_gpu_test.sh` for test,
   -> `runs/r53_ribc/rib/{val_col,test_col}`; 45,098 one-colour crops of the test regions take 13 min on one card).
5. Substituted dump, single pipeline, hybrid tables, fusion and file in one script:
   `TAG=r53f NAME=s23_fuse5t bash tools/runsh.sh bundle/ribc_sub.sh <log>` (-> `runs/d10r53f_cst`,
   `runs/merged/s20s_d10r53f/{val,test}/cands_s2h.parquet`, `subs/s23_fuse5t/submission.csv.zip`).
6. Other member sets on the same first member: write a member file like `pkg/mf_s24_fuse5g.txt`
   (`name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight`, first line = geometry) and run
   `NAME=<name> MF=<file> TAU=0.35 FILL=1 bash pkg/fuse_final.sh`. The script prints the held-out score of the first
   member and of the fusion before it writes the file.

Checks used before every upload: all 1,000 ids of `sample_submission.csv` present once, status ok for every well, zip test,
curve and point counts against the previous file, held-out score printed by the build.
Submit: `KAGGLE_CONFIG_DIR=/workspace kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f <zip> -m "<msg>"`.

## 5. How results are judged (rules learnt the hard way)

- Every change to the candidate table is compared with ONE fold assignment (`geo/seam_ctrl.py` via `bundle/rib_ctrl.sh`)
  and paired per well (`bundle/rib_pair.py`): refitting the second stage alone moves untouched wells by 0.02 each.
- Oracle numbers (labels used) are sizes of blocks, never forecasts.
- A lever is bounded with a cheap proxy or an oracle before anything is built or trained for it.

## 6. What is known about the remaining loss (held-out, best single model, reweighted)

| Block | Size if perfect | Status |
|---|---|---|
| Which curves the annotator chose (whole curves) | ~2.0 pt | no predictor found: other models, embeddings, well-level context, template neighbours, colour, geometry relative to annotated curves, track rectangles, more training wells, file metadata, printed curve names all measured at zero |
| Where a trace starts / stops, near-pairs | ~0.9 pt | end head and gap rules failed |
| Tracing inside bundles | ~0.3 pt | ~0.2 captured (submissions 13 and 14) |
| Keep/drop inside bundles | ~0.6 pt | colour-partner features: zero |
| Annotation not on the published scan | 1.1-1.3 pt | irreducible |

## 7. Parked for the return (12-08: "we shall also visit the hard-well retraining after 4 days")

**Hard wells in self-training for every fusion member.** Evidence so far: the trial model `g31_cst` equals its paired twin
`e21_cst` on held-out wells (+0.02 +- 0.11; b12 has 17 hard wells), but swapping it into the fusion at one sixth of the
weight moved the board from 0.9065 to 0.9070, and the two files differ mainly on the wells the pipeline is unsure about
(67 % of the disagreement in the 20 % of wells with clean share < 0.5). At DOUBLE weight the board gave 0.9067, i.e. no
dose-response: the board evidence is "small positive or nothing" (differences of 0.0002-0.0005 are at the resolution of
a 300-well board even for near-identical files). The retraining remains a bet that only the board can read.
Plan: (1) rebuild the pseudo-label set with the "carve" option from the CURRENT best fusion on test and held-out wells
(`pkg/mk_pseudo4.sh` is the template; `tools/make_pseudo.py ... '{"col":"f","table":"fused.parquet","hi":0.6,"lo":0.2,"carve":true}'`);
(2) retrain the three main members from their parents with `pseudo_min_clean 0.2` (13,000-15,000 steps each, 3.3 h per
model on one card); (3) dumps, single pipelines, bundle treatment on the new first member, fusion; (4) read on the board,
because held-out wells cannot size it. About 10-12 GPU-hours in total.

## 8. Final selection (two files count at the end) — policy updated 2026-12-12 

Two finals, BOTH must be top-1/2 files:
1. **(1)**: the validated production fusion (s24 members) + weight-aware re-drawing strokes: `subs/s32_g_WAg10K38`
   (public 0.9113, held-out +0.556 rew vs s15) or `subs/s33_g_WA37j512` (public 0.9106, held-out +0.618 rew; joins <= 512 px
   neutral on the 925 unseen-template wells). Pick by combined evidence (held-out + unseen ruler + board), not the board alone.
2. **(2)**: the test-focused self-trained fusion (`g1/tfocus_build.sh` -> `subs/s40_tfocus_strokes`) + the same strokes +
   any further lever that proves out; selected only if its board score beats the first file.
rule reading (12-12): only what the host explicitly prohibits is out (hand / outsourced labelling, non-model labels,
recovering the hidden test annotation / systematic LB probing, redistribution, 5 subs/day, 2 finals, teams <= 5, reproducible
code for winners); everything else, incl. the re-drawing lever and self-training on test images, is in.

(Superseded 12-08 note: submissions 15 / 14, `subs/s24_fuse5g` 0.9070 and `subs/s23_fuse5t` 0.9065.)

## 9. Loose ends

- `/workspace/scratch/pylibs` (easyocr) and `/workspace/scratch/ocr` (text boxes of the held-out wells):
  used for one measurement, not part of the pipeline, can be deleted.
- No process of this project is running during the pause. GPU allowance when work resumes has to be asked again.

## 10. State at the hard stop (2026-12-13 03:35 UTC)
- Board: 0.9125 / **0.9118 (us: s43b, 12-13)** / 0.9107 / 0.9083. 12-13 scores: s43b 0.9118 (per-mode 5-member test-focused, j256), s43a 0.9116 (j512),
  s43c 0.9101 / s44 0.9102 (full-mode; 9.54 GB accepted) / s45 0.9101 -> per-mode beats full-mode: keep 1-bit from s24.
- Final candidates: subs/s32_g_WAg10K38 (0.9113), subs/s33_g_WA37j512 (0.9106). All-in candidates: subs/s42_tf3_permode (0.9113),
  subs/s43_tf5_pm_j512, s43_tf5_pm_j256, s43_tf5_full_j512, s40_tfocus_strokes, s41_tf3_strokes (12-13 scores pending).
- Test-focused members: runs/{d10t,d11h,d12t,g31t,e22t} (8k steps on pseudo/s24_carve(_t), test x2); pipelines runs/merged/s28s_*, s27s_d11h,
  s28s_d10tr53f (bundle-treated, hybrid tables); fusion fs/s40_tfocus; scripts g1/tfocus_build.sh, tf5_permode.sh, build_test.py (BT_ALT_* per-mode).
- Next on resume: read the 12-13 scores; if the test-focused files beat 0.9113 -> round 2 with pseudo/s40_carve_pm (per-mode labels);
  else the finals are s32/s33  + best alternative. Then final selection (bootstrap) and the reproducibility package (>= 1 day).
- Method note: yardstick seed noise ~0.65 pt (hf_sth vs hf_sth2) -> single-seed arms cannot resolve < ~0.7 pt.

## 11. State 12-14 01:00 UTC (after the 12-13 pivot and the 12-14 readings)
- **Board: 1st, s52a1 = 0.9128** (round-1 five + d10x replicate, per-mode 1-bit from s24, K3.5 j256); popryho 0.9125, Youssef 0.9108.
  The round-1 per-mode family reads 0.9116-0.9128 (mean 0.9120); member changes move a file +-0.0007-0.0010 -> 1st place is inside
  board noise, not a robust margin. Real effects: round-1 test focus +0.0005-0.0010; round 2 -0.0017; test focus on 1-bit -0.0015;
  K4.2 +0.0002 (10.45 GB accepted).
- **Final selection rule:** by design (validated levers, seed-averaged, K4.2), not by max public score.
- **GPU 6 queue (q1211/plan_g6x.txt, log queue_g6x.log, host gpu-host-6):** e22x, g31x (x chain = round-1 replicates) ->
  z chain (targeted adaptation, s40_carve_pmu, ptest_u x4) -> g chain (round-1 recipe at 4k steps, dose) -> y remainder.
- **Drivers (g1/):** x_build, y_build, z_build, g_build (per member: singles, d10 bundle chain, swap / add fusions with family
  shares kept, per-mode files after 1 / 3 / 5 members and the chain alone), txy_build (t + x + y, 15 members), autosubmit_1214
  (all 5 slots used: s50u 0.9101, s46 0.9120, s52a1 0.9128, s53a1 0.9121, s52a3 0.9119).
- **Next:** a 12-15 uploader for chain-level reads (x5 alone, t + x at K4.2, z files, g5), then finals by design.

## 12. Test-focused members, per-mode stroke files, final candidates (added 2026-12-15)

**12.1 Pseudo-labels for the test focus** (labels come only from our own models; allowed by the rules).
- `g1/ps24.sh`: from the s24 fusion (held-out out-of-fold table `diag/shared/best_val/fused.parquet`, test table
  `fs/s24_fuse5g/mtest/d/fusedf.parquet`), `tools/make_pseudo.py` with `{"col":"f","hi":0.6,"lo":0.2,"carve":true}` (kept curves =
  f >= 0.6; a track's zone is dropped in a window where a candidate with 0.2 < f < 0.6 reaches into it), `tools/pseudo_merge.py`
  -> `pseudo/s24_carve` (1,409 wells: 994 test, 415 b12).
- `pseudo/s24_carve_t` = the same labels (npz symlinked) with `part = ptest` for test wells and `pval` for b12 wells, so the
  training sampler can boost test wells (`boost_part {"ptest": 2.0}` -> ~32 % of draws).

**12.2 Training the test-focused members** (round-1 recipe = the board optimum; 4k, 14k and targeted variants all lost):
plan lines for `pkg/gq.sh` (`GPU=<g> QLABEL=gpu-host-<g> PLAN=<file> bash tools/runsh.sh pkg/gq.sh <log>`):
`train <name> <base> 8000 {"init":"W/runs/<base>/final.pt","lr":0.0001,"warmup":300,"pseudo":"W/pseudo/s24_carve_t","pseudo_min_clean":0.2,"boost_part":{"ptest":2.0},"seed":<s>}`
then `dump <name> fvall,ftest`; bases `d10_cst, d12_cst, e22_cst, g31_cst`; the d11 member uses `pseudo/s24_carve` without boost.
Chains (seeds): t = d10t 70 / d12t 72 / d11h 51 / e22t 74 / g31t 73; x = 110-114; m = 170-174; n = 180-184.

**12.3 Member pipelines and fusions** (`g1/x_build.sh` is the template of every chain driver):
- single pipeline `PN=s52s_<name> MEMBERS="<name>" bash pkg/pipe_genN.sh`; the d10 member also gets the bundle chain:
  `bundle/rib_dump.py` (TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal; regions
  `bundle/regions_{val,test}_d10.parquet`; strands of `r53_ribc` / `r51_rib`) -> `runs/<name>r53f_cst`, its pipeline, and
  `bundle/mk_hybrid.py` -> `runs/merged/<pipe>r53f/{val,test}/cands_s2h.parquet` (geometry member, weight 2).
- fusion: member file `pkg/mf_<name>.txt` (`name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight`, first line =
  geometry), `NAME=<n> MF=<file> TAU=0.35 ONLYVAL=1 bash pkg/fuse_final.sh` (held-out) and `NAME=<n>_t ... FILL=1 SKIPVAL=1`
  (test side -> `fs/<n>_t/mtest/d/fusedf.parquet`). Weights keep each family's share (d10 family 1/3): with k members per family,
  weight = family weight x 2 / k; with whole chains the plain 2 / 1 scheme does it (`g1/big_build.sh <name> "<chains>" "<Ks>"`).

**12.4 Per-mode file with strokes** (1-bit wells from the s24 fusion: test focus costs 1-bit wells -0.0015 on the board):
`BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=fs/<fusion>_t/mtest/d BT_ALT_TABLE=fs/<fusion>_t/mtest/d/fusedf.parquet BT_ALT_COL=f
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cpu.sh 8 g1/build_test.py '<spec>' subs/<out>` with spec
`{"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,
"stroke_nd":0,"max_dot":2000,"K":4.2,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}` (K3.5 = 8.8 GB raw, K4.2 = 10.4 GB, K5 =
12.4 GB). The build checks 1,000 wells, errors, and that the 1-bit base frame is byte-identical to the s24 file (`base_identity 8/8`).

**12.5 Board record of the candidates (public)**: round-1 five K3.5 0.9118 (s43b), K4.2 0.9120 (s46); **round-1 five + d10x K3.5
0.9128 (s52a1, best)**; t + x (10) K4.2 0.9123; x alone 0.9119 (round 1 reproduces); losers: z (targeted) 0.9090, g (half dose)
0.9112, round 2 -0.0017, 1-bit focus -0.0015. Board noise for member changes +-0.0007-0.0010 -> finals by design.

## 13. Banked 2026-12-15 04:20 UTC 
- **Board: 1st, s52a1 = 0.9128** (round-1 five + d10x replicate, per-mode, K3.5 j256); popryho 0.9125 (unchanged since 12-11).
- Nothing runs except a read-only leaderboard watcher (every 30 min, `scratch/rogii/lbwatch/watch.log`). GPUs 5 and 6 released.
- Final candidates: s52a1 (0.9128, alternative) and s52a5K (round-1 five + x chain, 10 members, K4.2: 0.9123, seed-averaged). Built,
  not yet submitted: `subs/s52a_1_pm_j256_K42` (s52a1 at K4.2), `subs/s52a_5_pm_j256_K50` (K5, 12.4 GB size probe).
- Members on disk for a restart: round-1 t, chains x / y1 / z / g / k2 / q1 / m1 / n1 (dumps of d10m and d10n incomplete).
- To restart: GPU hosts with `QLABEL=gpu-host-<g>`, chain drivers `g1/<c>_build.sh`, uploader template `g1/autosubmit_1216.sh`.
- Still to do before 12-20 23:00 UTC: final selection on Kaggle; reproducibility package (section 12 holds the recipes).

## 14. Reproducibility package (2026-12-15) — `/workspace/rogii/repro/`
- `s52a1_with_strokes/` (`s52a1_with_strokes.ipynb`, `code/`, README, requirements) reproduces **s52a1 = 0.9128** (CSV md5 b015ae1e2131a0a25c28dcd1779239b4).
  `s52a1_without_strokes/` (`s52a1_without_strokes.ipynb`, `code/`) builds the same per-mode fusion **without strokes** (standard decoder): 1-bit wells
  byte-identical to s24 (0.9070, CSV md5 f22dd4b1...), other modes from the six test-adapted members (`s52a_1_t`, CSV md5 ed15bf17...).
- Code: comment-free; packaged by `scratch/rogii/repro_tools/pack.py` (CPU path: lib 09c3a32b + tools + bundle; path literals -> env
  RG_CODE / RG_DATA / RG_WORK / RG_TMP / RG_OUT; syntax tree checked unchanged) and `pack_gpu.py` (9 library versions `code/libv/v_*`
  = the snapshot each model was trained / dumped with; prep scripts; pseudo-label tools; `configs/lineage.json` (20 models, cfg + seed
  + library; c12_long stop_step 9947), `configs/dumps.json` (11 members x 2 sides), `configs/strands.json` (r51 / r53 jobs)).
  Gray-only `code/build/strokes.py` (= g1/build_test.py + variants_g1 'infl' path + l1lib, pruned to the used spec).
- Notebook cells: setup (switches RUN_PREP / RUN_TRAIN / RUN_DUMPS, default off) -> runner -> inputs -> GPU stage helpers -> stage A
  (train s24 lineage + specialists, dump s24 members, strands) -> 6 s24 pipelines (incl. transplant + hybrid) -> s24 fusion -> stage B
  (round-1 pseudo-labels s24_carve / s24_carve_t, train + dump the 6 test-adapted members) -> 8 test-adapted pipelines -> s52a1 fusion
  -> final file (with strokes: K3.5 j256 per mode; without: per-mode row merge) -> format check.
- Inputs `repro/artifacts/` (hard links, survive the tidy-up): `dumps/` (11 members x fvall / ftest, 3.2 GB), `bundle/` (r51 / r53
  strands, regions (+ _ok), ribbon / colour tables), `models/` (compact {ema, cfg, step} checkpoints of the 20 lineage models + root
  init a01r_init_r3 = a01r_s1024 @5500; EMA bit-identical to final.pt), `pseudo/` (8 lineage pseudo-label sets), `prep/` (store, ann,
  e06_agree — derived from the competition data, rebuilt with RUN_PREP, not for upload). `reference/`: the three original files.
- Kaggle dataset definitions in `repro/kaggle_datasets/` (code, artifacts).
- Upload of both notebook outputs: `repro/submit_1216.sh` (verifies CSV md5 against `repro/outputs/manifest.json`, waits until
  2026-12-16 00:05 UTC = 05:35 IST, submits with strokes, then without, follows the scores).
