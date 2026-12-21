# Index of all scripts

Generated from the first line of documentation of every script. Folders are explained in [the code guide](../08_code_guide.md).

## `research/library` (15 scripts)

| Script | What it does |
|---|---|
| `data.py` | Training / validation data: crops of the scans with every annotated curve as per-row intervals. A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows: img uint8 (H, W, 3) white padded lohi float32 (K, H, 2) per- |
| `geom.py` | Curve geometry: annotated polylines <-> per-row intervals (the natural form of a curve x(y)). A curve is a function x(y). For an integer row r the curve covers the x-interval swept between y = r-0.5 and y = r+0.5: lo[r] <= x <= hi[r]. Rows where the curve is a |
| `guard.py` | Resource guard shared by every job (CPU and GPU). Rules enforced here (cluster policy): * a job uses at most MAX_CORES (10) CPU cores -> affinity mask on the calling thread (inherited by threads / forked children created afterwards) + BLAS/OMP/torch thread cap |
| `guard_bak_1051.py` | Resource guard shared by every job (CPU and GPU). Rules enforced here (cluster policy): * a job uses at most MAX_CORES (10) CPU cores -> affinity mask on the calling thread (inherited by threads / forked children created afterwards) + BLAS/OMP/torch thread cap |
| `imio.py` | Image access for the well-log scans. The TIFFs come in several encodings (RGB / RGBA / palette / gray / 1-bit, LZW / CCITT / ...), all stripped. `read_rows(path, y0, y1)` decodes only the strips that cover the requested rows and always returns RGB uint8. `read |
| `infer.py` | Inference: scan -> metric windows -> CurveFormer -> per-window curve candidates (dumped) -> polylines. GPU stage (`predict_wells`, runs as a job in the GPU host process): for every 1600-row metric window of a well the model sees the window plus `pad` rows of c |
| `loss.py` | Set loss for CurveFormer: Hungarian matching of queries to annotated curves, zone-aware. Only the evaluation zone carries supervision: * mask losses are computed on zone pixels only (outside it real curves exist but nobody annotated them); * an unmatched query |
| `model.py` | CurveFormer: set prediction of curves as instance masks (one query = one curve). backbone (timm, strides 4..32) + a shallow full-resolution stem (stride 2) neck: transformer encoder on C5, FPN top-down -> P3, P4, P5 (memory of the decoder), mask features at st |
| `mt.py` | Metric helpers: the official metric module + per-window diagnostics built on its own internals. Everything here calls the organisers' code for sampling / clipping / matching, so the numbers are the official numbers; the extra functions only expose the intermed |
| `probe.py` | GPU probe: peak memory and speed of train / inference steps at several input sizes (synthetic input). Used before a real run to size batches under the shared-GPU memory cap. |
| `ribbon.py` | Ribbon specialist, step 0: run a model on NARROW crops around a bundle of curves, zoomed sideways (zero-shot test of whether single strands become separable when a strand is several mask cells wide). GPU job for the GPU host process (same conventions as infer. |
| `store.py` | Chunked, zstd-compressed RGB store with random row access (one file per scan). Layout: b"RGZ1" / H, W, C, CH, n (int64 x5) / offsets (int64 x (n+1), relative to the data start) / chunk bytes ... Every chunk holds CH rows (the last one fewer) of the (H, W, 3) u |
| `targets.py` | GPU-side targets and augmentation. rasterize(lohi, H, W) per-curve masks from per-row intervals (a curve is the set of pixels lo[y]-hw <= x <= hi[y]+hw, dilated by `vdil` rows so that horizontal sweeps are as thick as vertical strokes) zone_mask(zone, nz, H, W |
| `textread.py` | Printed text on the scans (curve names, scale labels) read with the open-source reader easyocr (public pretrained weights). GPU job for the GPU host process (same conventions as infer.main / ribbon.main): cfg: wells = [well id, ...], out_dir, win (1600), overl |
| `train.py` | Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so: * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA); * all logging goes to files in the run d |

## `research/tools` (274 scripts)

| Script | What it does |
|---|---|
| `after.sh` | wait until a marker line appears in a log, then run a queued arm.  env: WAITLOG, WAITFOR, then the env of tools/ft_arm.sh |
| `after_cont.sh` | wait for a marker line in a log, then continue a paused run (tools/chain_cont.sh).  env: WAITLOG, WAITFOR + env of chain_cont.sh |
| `analyze_dump.py` | CPU: where is the score lost? Per-window error decomposition of a prediction dump against the annotation. bash cpu.sh 8 tools/analyze_dump.py <pred_dir> [tau] For every scored window the official F matrix is computed between ALL candidates (prob >= 0.05) and t |
| `arm.sh` | GPU 0: one first-stage experiment ("arm") on the bench.  env: ARM (run name), BASE (run to start from, default x01_f0), |
| `arm_cmp.py` | Paired comparison of two runs scored on the same bench wells (b12 + out-of-fold bench wells of a fold model). FAM_SET=fold:0:2 python tools/arm_cmp.py <ref view> <arm view> (views hold s2_perwell.parquet from stage2.py cv) |
| `arm_eval.sh` | CPU: score an arm on the bench.  env: ARM, FOLD (default 0), REF (reference run, default x01_f0; its bench wells come from pred_ffold) |
| `bundle_1208/color_count.py` | Premise test: does the number of distinct INK COLOURS inside a tight ribbon tell how many curves are annotated there? Held-out wells (rgb / rgba / palette). Tight group = annotated curves whose median distance over common rows is <= 6 px (singletons included a |
| `bundle_1208/color_trace.py` | Feasibility: can the strands of an annotated bundle be followed by INK COLOUR at full resolution? For held-out wells, windows with >= 6 annotated curves: strands are grouped into ribbons (median distance <= 24 px); each strand's colour signature is taken under |
| `bundle_1208/color_trace2.py` | Feasibility: can the strands of an annotated bundle be followed by INK COLOUR at full resolution? For held-out wells, windows with >= 6 annotated curves: strands are grouped into ribbons (median distance <= 24 px); each strand's colour signature is taken under |
| `bundle_1208/early_col_cpu.py` |  |
| `bundle_1208/exact_colors.py` | Are bundle regions drawn in a few EXACT colours (digital-born logs)? Per predicted bundle region: non-white pixels, how many distinct RGB values cover 90 / 98 % of them, share of pure-grey ink (grid / black strands) against coloured ink. bash cpu.sh 8 exact_co |
| `bundle_1208/fuse_sp.py` | Fusion rule for SPECIALIST strands. In the production rule a member that did not see a candidate counts 0, so a strand that only the first member has (the specialist's) can reach at most 2/6. Variants for clusters whose representative is a specialist strand: f |
| `bundle_1208/gap_vis.py` | Are the gaps inside annotated ribbon strands the rows where the strand's own colour is NOT visible? For held-out ribbon strands with a pure colour (taken on rows where the strand is alone): every row of the strand's depth span is either annotated or inside a g |
| `bundle_1208/inside_flags.py` | Per candidate of a (merged) dump: does it belong to a predicted bundle region (>= 80 % of its rows inside a usable region)? bash cpu.sh 8 inside_flags.py <pred_dir> <out.parquet> |
| `bundle_1208/loss_split.py` | Where do kept candidates inside bundle regions lose F? One-to-one pairs (row-wise, 4 px) of the KEPT candidates (second-stage score >= 0.35) with the annotated strands of each predicted bundle region; the unmatched length of each pair is split into EXTENT (the |
| `bundle_1208/mk_crops.py` | Crop list for the ribbon zoom test: held-out windows with >= 6 annotated curves, ribbons = >= 4 strands whose median distance is <= 24 px, region = their extent +- 24 px, at most 330 px wide; up to 3 windows per well. |
| `bundle_1208/mk_hybrid.py` | Hybrid score tables for a substituted single pipeline: wells WITHOUT substituted regions take the second-stage scores of the base pipeline (their candidates are bit-identical), so that only treated wells change. python mk_hybrid.py <substituted merged name> <s |
| `bundle_1208/mk_ribbon_table.py` | Ribbon crops of ALL labelled wells for the strand specialist: windows with >= 4 annotated curves, ribbons = >= 3 strands whose median distance over >= 100 common rows is <= 24 px; region = their extent +- 24 px, at most 352 px wide. Up to NWIN random windows p |
| `bundle_1208/mk_ribbon_table_all.py` | Ribbon crops of ALL labelled wells for the strand specialist: windows with >= 4 annotated curves, ribbons = >= 3 strands whose median distance over >= 100 common rows is <= 24 px; region = their extent +- 24 px, at most 352 px wide. Up to NWIN random windows p |
| `bundle_1208/ocr/label_assoc.py` | Printed curve names -> curves. For every held-out well that has been read: text boxes whose words name a curve type are attached to the nearest candidate chain at the box's rows (horizontal distance between the box and the curve; a label counts when the neares |
| `bundle_1208/ocr/label_bound.py` | Upper bound for printed curve names: for every curve of the held-out wells that have been read, is there ANY curve-type word within DL px sideways of the curve at the word's rows (no uniqueness asked)? Reported for the curves the pipeline decides wrongly along |
| `bundle_1208/ocr/s2_text.py` | Keep/drop model with printed curve names as features. Per curve (chain): for each curve type the number of type words within 200 px (loose association, `bound_val.parquet`) and the same from the strict one-to-one attachment (`labels_val.parquet`). Same folds a |
| `bundle_1208/ocr/smoke.py` | Smoke test of the open-source text reader (easyocr, public pretrained weights) on ONE window of a held-out TRAINING scan that visibly carries curve names inside the tracks. CPU only. Nothing leaves the machine; the only network access is the one-time download  |
| `bundle_1208/ocr/smoke.sh` | bash /workspace/scratch/ocr/smoke.sh   (CPU, 8 cores, about two minutes) |
| `bundle_1208/rib_chain.sh` | After the specialist's training: (a) held-out read on the annotated bundle crops, (b) specialist on the predicted |
| `bundle_1208/rib_cpu_infer.py` | Early read of the specialist on CPU (the card is busy training it): the same crops and the same reduction as the GPU job `lib/ribbon.main_batched`, one crop at a time, float32. python rib_cpu_infer.py <ckpt> <out_dir> [crops.parquet] |
| `bundle_1208/rib_ctrl.sh` | Controlled comparison base (s13s_d10) vs a substituted single pipeline: ONE fold assignment, official metric. |
| `bundle_1208/rib_dump.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `bundle_1208/rib_dump_v1.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `bundle_1208/rib_dump_v2.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `bundle_1208/rib_dump_v3.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `bundle_1208/rib_dump_v4.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `bundle_1208/rib_eval.py` | Do the specialist's strands beat the production candidates inside held-out bundles? Geometry only: the annotated strands of every held-out ribbon crop are matched with (a) the candidates of the ordinary full-window dump, (b) the specialist's candidates on the  |
| `bundle_1208/rib_pair.py` | Paired per-well comparison of two official-metric result files (same wells): plain and mode-reweighted difference with standard errors; optionally split by wells in which the dump was substituted. python rib_pair.py <a per-well parquet> <b per-well parquet> [< |
| `bundle_1208/rib_regions.py` | Bundle regions from PREDICTIONS (what the test set allows): per window, candidates with prob >= PMIN and >= 50 mask rows; two candidates are tied when they share >= 50 mask rows and their median distance there is <= 24 px; a group of >= 3 tied candidates is a  |
| `bundle_1208/ribc_chain.sh` | After the COLOUR specialist's training: strands colour by colour (exact-colour regions) + unfiltered strands (the others) |
| `bundle_1208/ribc_chain2.sh` | After the COLOUR specialist's training (v2): held-out part first, test later on request. |
| `bundle_1208/ribc_gpu_test.sh` | GPU part of the test side: colour-by-colour strands on the predicted TEST regions (one job, one card). |
| `bundle_1208/ribc_restA.sh` | Remaining CPU steps of the colour chain, variant A (partner strands from the colour model's own unfiltered pass) |
| `bundle_1208/ribc_sub.sh` | Test side of the combined variant F -> submission file. |
| `bundle_1208/ribc_test.sh` | Test side of a colour specialist: strands on the predicted TEST regions (colour by colour + unfiltered) -> substituted |
| `bundle_1208/ribc_var.sh` | One held-out variant of the colour substitution: dump (options from the environment) -> pipeline -> controlled comparison. |
| `bundle_1208/ribc_varB.sh` | Variant B of the colour substitution: unfiltered partner strands (and the fallback for regions without exact colours) |
| `bundle_1208/s2_bag.py` | Does bagging the keep/drop model help? Same 5 folds for both: s0 = one fit per fold (production), sbag = mean of NB fits per fold, each on a bootstrap sample of the training WELLS with its own seed. bash cpu.sh 10 s2_bag.py <merged name> [NB=8] |
| `bundle_1208/s2_chain.py` | Does the first stage already see something in SOME windows of a curve (e.g. a printed label) that the keep/drop model averages away? Extra features per candidate from the whole chain of its curve: min / max / std of the model prob and of the quality score over |
| `bundle_1208/s2_flag.py` | Does the keep/drop model gain from knowing which candidates are specialist strands? Same folds as the controlled comparison; sB = production features, sF = + flag `is_sp` (+ `in_reg`: the window has a substituted region). bash cpu.sh 10 s2_flag.py <merged name |
| `bundle_1208/s2_modeout.py` | Does the keep/drop model need training wells of the SAME scan mode? (The rationale for cross-fitted first stages: the model is fitted on 415 held-out wells with only 25 palette and 31 one-bit wells, the test set has 184 + 192.) Same 5 folds; s0 = production (a |
| `bundle_1208/s2_tags.py` | Keep/drop model with the export fingerprint of the scan file as features (compression, rows per strip, resolution tags, number of tags, bytes per pixel, how many training wells share the fingerprint). Same folds; s0 production, sG with them. |
| `bundle_1208/s2_trf.py` | Keep/drop model with the transplant's side information (did a base candidate of an exact-colour bundle find a colour strand as partner, that strand's prob, their agreement, counts of confident colour strands and base candidates in the region). Same folds as ev |
| `bundle_1208/seam_ctrl.py` | Controlled test of the seam cut: ONE assignment of wells to folds (from the uncut table) for every variant. sA: second-stage models fitted on the UNCUT table, applied to the cut table's candidates of the held-out wells sB: models fitted on the cut table (same  |
| `bundle_1208/smoke_cpu.py` |  |
| `bundle_1208/strand_colors.py` | Exact ink colour of every annotated curve in the windows of the ribbon table: pixels at the annotated centre +-1 px on every annotated row, near-white dropped; modal RGB value, its share of the ink pixels and the runner-up. bash cpu.sh 8 strand_colors.py <ribb |
| `bundle_1208/sub_agree.py` | How much do two submission files differ, well by well? Agreement = the official window score of file B against file A taken as the annotation (zone = the whole scan), per test well; aggregated by mode / familiarity / confidence. |
| `bundle_1208/sub_check.py` | Strands inside substituted regions, before / after, against the annotation (row-wise F at 4 px, one-to-one). python sub_check.py <base pred dir> <substituted pred dir> <regions.parquet> [prob min 0.25] |
| `bundle_1208/trim_leaks.py` | Leak trimming. The zone is a set of track rectangles (x-extent of the annotated curves of a track, padded ~25 px). A curve of an UNANNOTATED neighbouring track that pokes into such a rectangle is cut there by the metric and counted as a spurious curve; the res |
| `bundle_1208/union_test.py` | Colour strands + unfiltered strands, ONE-TO-ONE replacement: every unfiltered strand that pairs with a colour strand (row-wise agreement within TOL px, F >= FMIN, Hungarian) is replaced by it; unfiltered strands without a partner stay (strands the colour pass  |
| `bundle_1208/viz_far.py` | Pictures of WHERE a kept bundle candidate is more than 4 px from its paired annotated strand. For the n-th worst region (by far rows): scan x6 with ALL annotated strands (thin grey), one annotated strand (green) and its paired prediction (magenta), around the  |
| `bundle_1208/viz_near.py` | Windows where a confidently kept candidate lies on an annotated curve but pairs with F < 0.5, in the interior of the annotated stretch. Picture per case: scan / annotation (green; other annotated curves grey) + this candidate (magenta) + other kept candidates  |
| `bundle_1208/viz_rib.py` | Picture of one held-out bundle crop: scan / annotation / production candidates / specialist strands (each strand its own colour), sideways x4, rows r0..r0+nrows. python viz_rib.py <eval parquet> <specialist dir> <rank> <r0> <nrows> <out.png> |
| `bundle_1208/viz_well.py` | One window of a held-out well, full width: scan (left) / zone (light yellow), annotated curves (green), kept candidates that pair (blue), kept candidates that never pair anywhere in the well (red), dropped candidates that are annotated (orange). python viz_wel |
| `bundle_1208/zs_eval.py` | Zero-shot ribbon zoom test: do strand-level candidates exist? For every held-out ribbon crop, the annotated strands are matched one-to-one (row-wise agreement within 4 px, F >= 0.5) with the candidates of (a) the ordinary full-window dump, (b) the same model o |
| `chain0a.sh` | GPU 0 queue, 2026-12-06: cross-fitted first stage. |
| `chain0b.sh` | GPU 0 queue (2026-12-06, second version): cross-fitted first stage. |
| `chain0c.sh` | GPU 0, inserted between the first fold model's dumps and the second fold model (which waits on runs/HOLD_x02_f1): |
| `chain0d.sh` | GPU 0 queue (2026-12-06, second version): cross-fitted first stage. |
| `chain0e.sh` | GPU 0, between the first fold model's dumps and the second fold model (which waits on runs/HOLD_x02_f1): |
| `chain0f.sh` | GPU 0 (17:08 UTC 12-06; the fold model x01_f0 is paused at step 9,157 and can be resumed from its last.pt): |
| `chain0g.sh` | GPU 0 (18:25 UTC 12-06): after the independence probe's dump, resume the ConvNeXt-B run e01_cnb (step 16,151 of 36,000) |
| `chain1b.sh` | GPU 1 from 21:40 UTC 12-06: (1) c09_all (already training) -> final -> test dump; |
| `chain3b.sh` | GPU 3 queue: when the long continuation is done -> final.pt -> its test dump (the held-out dump runs on GPU 4) |
| `chain3c.sh` | GPU 3, last block of the day: forward-order test dump of the second-generation distilled model c04_st |
| `chain4b.sh` | GPU 4 queue (second half of the day): c02_st dumps -> dry run of the final with c03_long's step-16000 EMA -> c03_long final held-out dump |
| `chain4c.sh` | GPU 4, last block of the day: second-generation distilled model c04_st (c03_long final + pseudo-labels of the |
| `chain_all.sh` | All-data members (the held-out part b12 joins the training set, drawn 3x as often) on one GPU: |
| `chain_cont.sh` | Resume a paused training run on one GPU, then dump the listed well sets.  env: GPU, E (run), STEPS (its final step), |
| `chain_gpu2.sh` | GPU 2 queue: (training-well dumps running) -> plain fine-tune control -> self-training fine-tune (pseudo-labelled b12 + test) |
| `chain_gpu3.sh` | GPU 3 queue: when c01_r3 is final, pause the ConvNeXt-B run (resumable from its last.pt) and train the long plain |
| `chain_gpu4.sh` | GPU 4 queue: c01_r3 final dumps (held-out, test, training-well sample) -> self-training continuation c02_st -> its dumps |
| `chain_new.sh` | Train a model on one GPU (fresh or resumed), then dump the listed well sets. |
| `cleanup_all.sh` | End-of-day cleanup . Stops ONLY this project's processes, by PID: |
| `cmp_modes.py` | Paired comparison of two single-model pipelines on b12 by image mode, scan width and template familiarity. python tools/cmp_modes.py <ref early dir> <arm early dir> (folders written by tools/early_cv.sh) |
| `ctx_dump.sh` | GPU 0, between the c06 arm and the resumed e01 run: half-resolution, long-context dump of b12 with the scale-augmented |
| `ctx_feats.py` | CPU: score the candidates of a reference dump with a second, half-resolution view of the same wells. bash cpu.sh 8 tools/ctx_feats.py <ref_dump_dir> <half_res_dump_dir> <out.parquet> [shrink=2] For every reference candidate (id, ya, k): the half-resolution can |
| `deadline_stop.sh` | Safety valve for the last submission of the day: if the long continuation is still training at the deadline, ask it |
| `dec_eval.py` | CPU: official metric of a scored candidate table under a given decoder (env DEC_JSON). DEC_JSON='{"group":4}' bash cpu.sh 8 tools/dec_eval.py <pred_dir> <table.parquet> <col> <tau[,tau2..]> <tag> |
| `dice_sel.py` | CPU: keep/drop by maximising the expected window score instead of a fixed threshold. A window's score is the Dice coefficient between the kept set and the annotated set (weighted by F), so the best cut depends on how certain the other candidates of the window  |
| `dist_profile.py` | CPU: how far are matched predictions from the annotation? Distance profile of the pairs of a pipeline. bash cpu.sh 8 tools/dist_profile.py <pred_dir> [tau] [col] For every matched (prediction, annotated curve) pair: share of predicted length farther than d px  |
| `early_cv.sh` | CPU: early read of a model from its held-out dump alone (before the test dump exists): table, 5-fold second stage, |
| `embscore.py` | CPU: an honest classifier on the first stage's query embeddings. The class head of the first stage is fitted on its own training wells and over-fits them (training class loss 0.28, held-out 0.39). A cross-fitted model gives out-of-fold candidates WITH their qu |
| `eval_pseudo.py` | CPU: quality of pseudo-annotations where the truth is known (held-out wells). bash cpu.sh 8 tools/eval_pseudo.py <pseudo_dir> Per well the pseudo curves are scored against the true annotation; windows covered by a pseudo zone ("clean" windows) are reported sep |
| `final_pipeline.sh` | CPU: last submission of the day - consensus merge of up to four first-stage models, second stage on merged candidates. |
| `floor_cmp.sh` | CPU: do the low-score candidates (class score 0.002 .. 0.05) pay? Same held-out dump, second stage cross-validated |
| `floor_pipeline.sh` | CPU: the single-model pipeline on a dump read with a floor on the class score (MIN_PROB): symlinked views of the dump |
| `ft_arm.sh` | One fine-tune experiment on the full-data model, evaluated on b12.  env: GPU (0/1), ARM (run name), CFGX (extra training cfg json |
| `ft_resume.sh` | resume a paused fine-tune arm (its run.py resumes from last.pt), then dump b12.  env: GPU, ARM, STEPS (default 4000) |
| `fuse_eval.py` | CPU: late fusion of pipelines. Input: a consensus merge of RESCORED dumps (member score = second-stage probability). bash cpu.sh 8 tools/fuse_eval.py <merged_dir> '<json rules>' [taus] Rules: {"name": [w0, w1, ...]} cluster score = sum_m w_m * p_m / sum of the |
| `fuse_probe.sh` | CPU: late fusion of the reference pipeline (submission 6: merge c03_long + c04_st with its out-of-fold second-stage |
| `fuse_sub.sh` | CPU: late fusion of several pipelines -> held-out score for a set of weightings -> submission file for ONE of them. |
| `make_pseudo.py` | CPU: confident predictions on (test) wells -> pseudo-annotations in the training format (self-training). bash cpu.sh 8 tools/make_pseudo.py <pred_dir> <out_dir> '{"col":"s2","hi":0.6,"lo":0.2}' Per window a candidate is positive (score >= hi), negative (score  |
| `make_sub.py` | CPU: window dumps of the test wells -> submission.csv.zip (checked against the metric's own input rules). bash cpu.sh 8 tools/make_sub.py <pred_dir> <out_zip> '<json: tau, col ("prob" / "s2"), use_mult, mult_tau, zmin>' With col = "s2" the scores come from <pr |
| `merge_cv.sh` | CPU: does a consensus merge of these held-out dumps beat the single models? merge -> table -> 5-fold second stage. |
| `merge_dumps.py` | CPU: consensus merge of window candidates from several models and / or test-time views. bash cpu.sh 8 tools/merge_dumps.py <out_dir> '{"f_min":0.6,"views":[1,1]}' <pred_dir_A> [<pred_dir_B> ...] Every (dump folder, view) is one "member". Per window the members |
| `merge_pipeline.sh` | CPU: two first-stage models -> consensus-merged candidates -> second stage -> submission file. |
| `mkrun.py` | Create a GPU job for the GPU host process: snapshot the library under a unique package name and write the entry script. python tools/mkrun.py train <exp> '<json cfg overrides>' python tools/mkrun.py predict <exp> <tag> '<json cfg>' (cfg: ckpt, wells = "val" /  |
| `mkview.py` | CPU: a view of several dumps as one folder (symlinks) with one candidate table, restricted to a list of wells. python tools/mkview.py <out_dir> <wells spec / - > <dump_dir> [<dump_dir> ...] (spec as in mkrun: bench:0:2, val_all, ...) Used to score a first-stag |
| `mover_e12.sh` | moves finished dumps of the reverse-order test job into the forward job's folder; stops the reverse job at the end |
| `oracle_ladder.py` | CPU: loss budget of a full pipeline (dump + second-stage scores) on held-out wells, per error class, mode-reweighted. bash cpu.sh 8 tools/oracle_ladder.py <pred_dir> [tau] [col] For every scored window: official F between all counted candidates and the annotat |
| `pair_causes.py` | CPU: why is a matched pair below F = 1? Per pair the unmatched length is split into over : predicted points in rows where the annotated curve does not exist (no annotated point within +-6 rows) pdev : predicted points farther than 4 px although the annotated c |
| `pair_stats.py` | CPU: per matched pair - precision, recall, F, predicted / annotated length, mask width. bash cpu.sh 8 tools/pair_stats.py <pred_dir> <table.parquet> <col> <tau> -> <pred_dir>/pairs_<col>_<tau>.parquet |
| `pipe_all.sh` | CPU: submission from the all-data member c09_all merged with c03_long, built EXACTLY like submission 6 (production merge |
| `pipe_merge_val.sh` | CPU: consensus merge of several first-stage models (held-out and test dumps), then tools/pipe_val.sh on the merged set. |
| `pipe_val.sh` | CPU: one first-stage model (or one merged set) -> second stage fitted on the held-out wells only -> submission file. |
| `pipe_xfit.sh` | Cross-fit route, evaluation part (CPU). env: X = run (e.g. x01_f0), FLOOR = class-score floor for reading the dumps (default 0.05) |
| `pipeline.sh` | CPU: from validation + test dumps of one model to scored candidates and submission files. |
| `pkg_1207/agg.py` |  |
| `pkg_1207/auto_eval.sh` | CPU, starts by itself when the held-out dumps of the new pair exist: like-for-like single-model pipelines, the swapped |
| `pkg_1207/chain_gen2.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `pkg_1207/chain_gen3.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `pkg_1207/chain_gen4.sh` | Next generation on one GPU, starts when the previous queue has finished: |
| `pkg_1207/chain_main.sh` | GPU 1, main lineage: (c10_long is training) -> c12_long = c10_long + 24,000 supervised steps, started the moment c10 ends |
| `pkg_1207/chain_side.sh` | GPU 2, side branch + service for the main lineage: |
| `pkg_1207/cut_dump.py` | CPU: copy of a dump in which every candidate that crosses a detected section seam is split into two candidates (before the candidate table and the second stage are built). bash cpu.sh 8 cut_dump.py <pred_dir> <cuts.parquet (id, y, x0, x1, score)> <out_dir> [mi |
| `pkg_1207/dec_oracle.py` | Compare the base decoder with an alternative on the same kept candidates, pair by pair (annotated curve identity): scores of each, the per-pair oracle (best decode per annotated curve), and which curves prefer which decode. |
| `pkg_1207/dec_sweep_d10.sh` | held-out: is the decoder still at its optimum for the long self-training model? (official metric, d10 single pipeline) |
| `pkg_1207/ev_lfo.sh` |  |
| `pkg_1207/ev_tau.sh` |  |
| `pkg_1207/fam_prior.py` | Family prior from the ANNOTATIONS of the training wells (no model involved): per (width, mode) family, along x: ctr = mean number of annotated curves per well centred there (smoothed), cov = share of wells with an annotated curve passing there, zone = share of |
| `pkg_1207/fill_table.py` | Risk-free fill: in every window in which no candidate reaches tau, the top candidate (score >= floor) is lifted to tau + 0.01. An empty window scores 0 if it is scored at all, so an extra curve there cannot lower the window score. python fill_table.py <in_tabl |
| `pkg_1207/final_val.sh` | held-out fusions among the long self-training models (run when both single pipelines have their held-out tables) |
| `pkg_1207/final_val5.sh` | held-out guard for the five-model fusion (runs when both new single pipelines have their held-out tables) |
| `pkg_1207/fuse4_val.sh` | held-out: late fusion of submission 9's pipeline (geometry) with the single pipelines of c05_st and c04_st and the new pair (c10_long, c11_st) |
| `pkg_1207/fuse6_val.sh` | held-out: late fusion of six lineage pipelines (submission 9's geometry first): do singles of pair members add, where does it saturate |
| `pkg_1207/fuse_final.sh` | CPU: late fusion of pipelines -> held-out check of ONE fixed rule (plus the first member alone) -> fused test table -> submission file. |
| `pkg_1207/fuse_twins.sh` | held-out: late fusion of submission 9's pipeline with the single-model pipelines of the two self-trained twins |
| `pkg_1207/fuse_val_many.sh` | CPU, held-out only: one merge of many rescored pipelines, several fixed weightings. |
| `pkg_1207/geo_mean_val.sh` | held-out: the six-member fusion with row-wise consensus geometry instead of the first member's geometry |
| `pkg_1207/geo_pairs.py` | Per-pair geometry decomposition on b12 (production pipeline): for every matched pair, where do the points that miss the 4-px tolerance sit (outside the other curve's depth extent / near miss 4-8 px / mid 8-24 / far > 24), and what would each class be worth in  |
| `pkg_1207/geo_rep_val.sh` | held-out: the six-member fusion with the geometry of a different first member / of the most confident member |
| `pkg_1207/gq.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `pkg_1207/leak_table.py` | Where is the score lost, by how sure the pipeline is about a well (clean share of its pseudo-annotation, known for held-out AND test wells), for submission 9's pipeline and for d10: level, and what each perfect repair would give. |
| `pkg_1207/mk_pseudo.sh` | pseudo-annotations for the next self-training step, from the production pipeline (held-out wells: out-of-fold scores; test: final model) |
| `pkg_1207/mk_pseudo2.sh` | pseudo-annotations for the NEXT self-training step, from the new pair's pipeline (held-out: out-of-fold scores; test: final model) |
| `pkg_1207/mk_pseudo3.sh` | pseudo-annotations from the d10_cst single pipeline (held-out: out-of-fold scores; test: final model) |
| `pkg_1207/mk_pseudo4.sh` | pseudo-annotations from the fused pipeline of submission 11 (held-out: fusion of out-of-fold scores; test: final models) |
| `pkg_1207/more_members_val.sh` | held-out side of extra fusion members that need no GPU: c03_long as a single pipeline and two cross pairs |
| `pkg_1207/more_members_val2.sh` | held-out side of three more candidate members (single pipelines of the scale / rendering / piloted fine-tunes of c03_long) |
| `pkg_1207/mult_eval.py` | Official metric of the production pipeline when multiplicity copies are emitted (P(count >= 2) >= mult_tau). |
| `pkg_1207/pairs_d10_val.sh` |  |
| `pkg_1207/pipe_gen.sh` | CPU: two first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV + final fit) -> test scores |
| `pkg_1207/pipe_genN.sh` | CPU: N first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV [+ final fit, test scores, file]). |
| `pkg_1207/route.py` | Family-routed keep/drop scores for the test wells: a well whose (width, mode) family has NO held-out well (the second stage never saw the family) but >= MIN_X wells among the extra training wells takes its scores from the model fitted on held-out + extra wells |
| `pkg_1207/route_batch1.sh` |  |
| `pkg_1207/route_member.sh` | CPU: family-routed keep/drop scores for one pipeline's test table.   env: PN (name under runs/merged and subs) |
| `pkg_1207/route_prod.sh` | CPU: family-routed keep/drop scores for the production pipeline's test table (submission 9's models) |
| `pkg_1207/run_B.sh` |  |
| `pkg_1207/run_C.sh` |  |
| `pkg_1207/run_dec_variants.sh` | per-pair tables of the d10 pipeline under alternative decoders (same kept candidates): which pairs want sweeps, which the centre line |
| `pkg_1207/run_fp.sh` |  |
| `pkg_1207/run_join.sh` |  |
| `pkg_1207/run_lfo.sh` |  |
| `pkg_1207/run_lfod.sh` |  |
| `pkg_1207/run_lfox.sh` |  |
| `pkg_1207/run_pairs.sh` |  |
| `pkg_1207/run_single2.sh` |  |
| `pkg_1207/run_single3.sh` |  |
| `pkg_1207/run_singles.sh` |  |
| `pkg_1207/run_thr.sh` |  |
| `pkg_1207/run_wrap.sh` |  |
| `pkg_1207/s2_feats.py` | Extra inputs for the keep/drop stage (computable for any dump, no labels): where a window lies inside the range in which the well / the candidate's chain shows curves, and the importance of a well's (mode x familiarity) cell in the test set. |
| `pkg_1207/s2_fp.py` | Keep/drop stage with a FAMILY PRIOR built from the annotations of the training wells of the same (width, mode) family. Well-grouped CV (family present among the stage's own training wells) and leave-family-out. bash cpu.sh 8 s2_fp.py <val_pred_dir> <out.parque |
| `pkg_1207/s2_lab.py` | Keep/drop-stage variants on the production candidate table, all out-of-fold by well (same 5 folds as production). Writes one score column per variant; the official metric is run on the columns afterwards (tools/dec_eval.py). bash cpu.sh 8 s2_lab.py <val_pred_d |
| `pkg_1207/s2_lab2.py` | Second pass of the keep/drop stage (out-of-fold stacking by well) and the risk-free 'fill empty windows' rule. bash cpu.sh 8 s2_lab2.py <val_pred_dir> <lab1.parquet (column base)> <out.parquet> |
| `pkg_1207/s2_lfo.py` | Keep/drop stage under LEAVE-FAMILY-OUT validation. 245 test wells (24.5 %) belong to (width, mode) families that have no well among the 415 held-out wells the second stage is fitted on; the usual CV (grouped by well) never tests that. Folds here hold out whole |
| `pkg_1207/s2_lfod.py` | Leave-family-out check of the second stage on one pipeline's held-out table, with / without the extra training-well rows (the evidence behind family routing, repeated for a new first-stage model). bash cpu.sh 8 s2_lfod.py <val_pred_dir> <out.parquet> |
| `pkg_1207/s2_lfox.py` | Does adding candidates of TRAINING wells (all 1-bit / palette training wells + 520 others, dumps of 12-04) to the second stage's training set repair the unseen-family penalty? Leave-family-out on b12 with / without the extra rows, and the ordinary well-grouped |
| `pkg_1207/seam_apply.py` | Apply a fitted seam classifier to the gap events of wells without labels (test) and write the cut file. bash cpu.sh 4 seam_apply.py <events.parquet> <model.txt> <cuts_out.parquet> |
| `pkg_1207/seam_debug.py` |  |
| `pkg_1207/seam_eval.sh` |  |
| `pkg_1207/seam_events.py` | Every vertical gap inside a KEPT candidate of the d10 pipeline on held-out wells: is the annotation one object across the gap (a null) or two objects (a section seam)? Plus image features of the gap rows (blank band, full-width dark line), how many kept candid |
| `pkg_1207/seam_events_p.py` | Every vertical gap inside a KEPT candidate of the d10 pipeline on held-out wells: is the annotation one object across the gap (a null) or two objects (a section seam)? Plus image features of the gap rows (blank band, full-width dark line), how many kept candid |
| `pkg_1207/seam_member.sh` | One model -> its seam-cut twin as a pipeline member: seams detected on its own candidates (classifier fitted on held-out |
| `pkg_1207/seam_model.py` | Out-of-fold seam classifier on the gap events (grouped by well) + precision / recall table. |
| `pkg_1207/seam_oracle_val.sh` |  |
| `pkg_1207/seam_pipeline_val.sh` | held-out test of "cut candidates at detected section seams BEFORE the keep/drop stage" for one model.   env: RUN (e.g. d10_cst) |
| `pkg_1207/seam_variant.sh` | held-out variant of the seam cut: env RUN, CMIN (classifier threshold), SUF (name suffix), FULLW=1 (seams supported by >= 2 events cut the whole width) |
| `pkg_1207/split_eval.py` | Official metric when the parts of a kept candidate that are separated by a vertical gap become SEPARATE curve objects under a rule (gap >= G rows and horizontal offset across the gap >= J px), instead of parts of one object (null gap). SPLIT_RULES='16:0,32:8,. |
| `pkg_1207/unmatched.py` | Classify every unmatched annotated curve and every unmatched kept prediction on b12 (production pipeline) by its relation to the other side: lies on a curve that is matched elsewhere (split / merge / duplicate), partial, or clean. |
| `pkg_1207/viz_test.py` | Test well, one window: scan with the candidates of the fused pipeline drawn by score (green >= 0.6 kept for sure, orange 0.35-0.6 kept but unsure, red 0.2-0.35 dropped but unsure, grey < 0.2). python viz_test.py <well> <ya> [scale] |
| `pkg_1208/auto_eval.sh` | CPU, starts by itself when the held-out dumps of the new pair exist: like-for-like single-model pipelines, the swapped |
| `pkg_1208/chain_gen2.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `pkg_1208/chain_gen3.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `pkg_1208/chain_gen4.sh` | Next generation on one GPU, starts when the previous queue has finished: |
| `pkg_1208/chain_main.sh` | GPU 1, main lineage: (c10_long is training) -> c12_long = c10_long + 24,000 supervised steps, started the moment c10 ends |
| `pkg_1208/chain_side.sh` | GPU 2, side branch + service for the main lineage: |
| `pkg_1208/dec_sweep_d10.sh` | held-out: is the decoder still at its optimum for the long self-training model? (official metric, d10 single pipeline) |
| `pkg_1208/ev_lfo.sh` |  |
| `pkg_1208/ev_tau.sh` |  |
| `pkg_1208/fam_prior.py` | Family prior from the ANNOTATIONS of the training wells (no model involved): per (width, mode) family, along x: ctr = mean number of annotated curves per well centred there (smoothed), cov = share of wells with an annotated curve passing there, zone = share of |
| `pkg_1208/fill_table.py` | Risk-free fill: in every window in which no candidate reaches tau, the top candidate (score >= floor) is lifted to tau + 0.01. An empty window scores 0 if it is scored at all, so an extra curve there cannot lower the window score. python fill_table.py <in_tabl |
| `pkg_1208/final_val.sh` | held-out fusions among the long self-training models (run when both single pipelines have their held-out tables) |
| `pkg_1208/final_val5.sh` | held-out guard for the five-model fusion (runs when both new single pipelines have their held-out tables) |
| `pkg_1208/final_val6.sh` | held-out guard for today's last two submissions: the five members of submission 14 plus the hard-well model g31 |
| `pkg_1208/fuse4_val.sh` | held-out: late fusion of submission 9's pipeline (geometry) with the single pipelines of c05_st and c04_st and the new pair (c10_long, c11_st) |
| `pkg_1208/fuse6_val.sh` | held-out: late fusion of six lineage pipelines (submission 9's geometry first): do singles of pair members add, where does it saturate |
| `pkg_1208/fuse_final.sh` | CPU: late fusion of pipelines -> held-out check of ONE fixed rule (plus the first member alone) -> fused test table -> submission file. |
| `pkg_1208/fuse_twins.sh` | held-out: late fusion of submission 9's pipeline with the single-model pipelines of the two self-trained twins |
| `pkg_1208/fuse_val_many.sh` | CPU, held-out only: one merge of many rescored pipelines, several fixed weightings. |
| `pkg_1208/geo_mean_val.sh` | held-out: the six-member fusion with row-wise consensus geometry instead of the first member's geometry |
| `pkg_1208/geo_rep_val.sh` | held-out: the six-member fusion with the geometry of a different first member / of the most confident member |
| `pkg_1208/gq.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `pkg_1208/mk_pseudo.sh` | pseudo-annotations for the next self-training step, from the production pipeline (held-out wells: out-of-fold scores; test: final model) |
| `pkg_1208/mk_pseudo2.sh` | pseudo-annotations for the NEXT self-training step, from the new pair's pipeline (held-out: out-of-fold scores; test: final model) |
| `pkg_1208/mk_pseudo3.sh` | pseudo-annotations from the d10_cst single pipeline (held-out: out-of-fold scores; test: final model) |
| `pkg_1208/mk_pseudo4.sh` | pseudo-annotations from the fused pipeline of submission 11 (held-out: fusion of out-of-fold scores; test: final models) |
| `pkg_1208/more_members_val.sh` | held-out side of extra fusion members that need no GPU: c03_long as a single pipeline and two cross pairs |
| `pkg_1208/more_members_val2.sh` | held-out side of three more candidate members (single pipelines of the scale / rendering / piloted fine-tunes of c03_long) |
| `pkg_1208/pairs_d10_val.sh` |  |
| `pkg_1208/pipe_gen.sh` | CPU: two first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV + final fit) -> test scores |
| `pkg_1208/pipe_genN.sh` | CPU: N first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV [+ final fit, test scores, file]). |
| `pkg_1208/route.py` | Family-routed keep/drop scores for the test wells: a well whose (width, mode) family has NO held-out well (the second stage never saw the family) but >= MIN_X wells among the extra training wells takes its scores from the model fitted on held-out + extra wells |
| `pkg_1208/route_batch1.sh` |  |
| `pkg_1208/route_member.sh` | CPU: family-routed keep/drop scores for one pipeline's test table.   env: PN (name under runs/merged and subs) |
| `pkg_1208/route_prod.sh` | CPU: family-routed keep/drop scores for the production pipeline's test table (submission 9's models) |
| `pkg_1208/run_B.sh` |  |
| `pkg_1208/run_C.sh` |  |
| `pkg_1208/run_D.sh` |  |
| `pkg_1208/run_E.sh` |  |
| `pkg_1208/run_FG.sh` |  |
| `pkg_1208/run_fp.sh` |  |
| `pkg_1208/run_join.sh` |  |
| `pkg_1208/run_lfo.sh` |  |
| `pkg_1208/run_lfod.sh` |  |
| `pkg_1208/run_lfox.sh` |  |
| `pkg_1208/run_pairs.sh` |  |
| `pkg_1208/run_single2.sh` |  |
| `pkg_1208/run_single3.sh` |  |
| `pkg_1208/run_singles.sh` |  |
| `pkg_1208/run_thr.sh` |  |
| `pkg_1208/run_wrap.sh` |  |
| `pkg_1208/s2_feats.py` | Extra inputs for the keep/drop stage (computable for any dump, no labels): where a window lies inside the range in which the well / the candidate's chain shows curves, and the importance of a well's (mode x familiarity) cell in the test set. |
| `pkg_1208/s2_fp.py` | Keep/drop stage with a FAMILY PRIOR built from the annotations of the training wells of the same (width, mode) family. Well-grouped CV (family present among the stage's own training wells) and leave-family-out. bash cpu.sh 8 s2_fp.py <val_pred_dir> <out.parque |
| `pkg_1208/s2_lab.py` | Keep/drop-stage variants on the production candidate table, all out-of-fold by well (same 5 folds as production). Writes one score column per variant; the official metric is run on the columns afterwards (tools/dec_eval.py). bash cpu.sh 8 s2_lab.py <val_pred_d |
| `pkg_1208/s2_lab2.py` | Second pass of the keep/drop stage (out-of-fold stacking by well) and the risk-free 'fill empty windows' rule. bash cpu.sh 8 s2_lab2.py <val_pred_dir> <lab1.parquet (column base)> <out.parquet> |
| `pkg_1208/s2_lfo.py` | Keep/drop stage under LEAVE-FAMILY-OUT validation. 245 test wells (24.5 %) belong to (width, mode) families that have no well among the 415 held-out wells the second stage is fitted on; the usual CV (grouped by well) never tests that. Folds here hold out whole |
| `pkg_1208/s2_lfod.py` | Leave-family-out check of the second stage on one pipeline's held-out table, with / without the extra training-well rows (the evidence behind family routing, repeated for a new first-stage model). bash cpu.sh 8 s2_lfod.py <val_pred_dir> <out.parquet> |
| `pkg_1208/s2_lfox.py` | Does adding candidates of TRAINING wells (all 1-bit / palette training wells + 520 others, dumps of 12-04) to the second stage's training set repair the unseen-family penalty? Leave-family-out on b12 with / without the extra rows, and the ordinary well-grouped |
| `policy.py` | CPU: a well-level "annotation policy" model on out-of-fold candidates of a cross-fitted first stage. Which curves of a well were traced is a decision about the well as a whole (one of three coincident resistivity curves, the gamma ray but not the tension curve |
| `probe_e01.sh` | GPU 0: 17-minute probe between two steps of the running queue (which waits on runs/HOLD_c05_st_ftest): |
| `pseudo_merge.py` | CPU: join pseudo-annotation folders (held-out wells from out-of-fold scores, test wells) into one training set. bash cpu.sh 2 tools/pseudo_merge.py <out_dir> <name=dir> [<name=dir> ...] |
| `pseudo_watch.sh` | CPU: as soon as the held-out and test candidate tables of the new model exist, make better pseudo-annotations for the |
| `rescore_dump.py` | CPU: write a copy of a dump in which every candidate's score is its second-stage score (late fusion of pipelines: the consensus merge then averages second-stage probabilities instead of raw class scores). bash cpu.sh 8 tools/rescore_dump.py <pred_dir> <table.p |
| `retable_cv.sh` | CPU: rebuild the candidate table of a dump under the current decoder defaults (registration shift, float coordinates) |
| `row_profile.py` | CPU: does prediction quality depend on the row position inside the 1600-row window? (training crops are 1024 rows, inference windows 1664 rows.) bash cpu.sh 8 tools/row_profile.py <pred_dir> <table.parquet> <col> <tau> For every INTERIOR scored window (annotat |
| `runsh.sh` | Start a pipeline script detached, as a private copy under a neutral file name (the process list then shows neither |
| `s2_bag.py` | CPU: how noisy is one second-stage fit, and does bagging help? bash cpu.sh 8 tools/s2_bag.py <val_pred_dir> [n_bag=12] Same 5 well-folds for every variant; official metric at tau 0.3 / 0.35 / 0.4; paired per-well comparison. single_s : one LightGBM (800 x 31,  |
| `s2_extra.py` | CPU: do extra per-candidate features add to the second stage? bash cpu.sh 8 tools/s2_extra.py <val_pred_dir> <extra.parquet> [cols] Same 5 well-folds, production model size; base features vs base + extra (and chain means of the extra columns). |
| `score_dump.py` | CPU: window dumps -> submission curves -> official metric, for a grid of post-processing settings. bash cpu.sh 8 tools/score_dump.py <pred_dir> [json grid] e.g. '{"tau":[0.3,0.4,0.5]}' Reports the plain mean over wells, the mean per image mode and the mode-rew |
| `shift_scan.py` | CPU: is the annotation offset from the ink? Official score of the pipeline's curves after a rigid shift (dx, dy). bash cpu.sh 8 tools/shift_scan.py <pred_dir> [tau] [col] Reports (a) the mean score for every global shift (a systematic bias would show as an opt |
| `split_oracle.py` | CPU: upper bound of cutting predictions where one annotated curve ends and the next begins (sectioned annotation). bash cpu.sh 8 tools/split_oracle.py <pred_dir> [tau] [col] An emitted candidate that covers two or more annotated curves lying one after the othe |
| `stack_cv.sh` | CPU: learned stacking on a late-fusion merge (members = pipelines rescored with their out-of-fold second-stage scores): |
| `stage2.py` | Second stage: keep / drop decision per window candidate (CPU, LightGBM). The first-stage model traces well (tolerant F ~0.93 on pairs); most of the lost score is which candidates are emitted (spurious duplicates, unannotated curves, good candidates below thres |
| `stage2_bak_0940.py` | Second stage: keep / drop decision per window candidate (CPU, LightGBM). The first-stage model traces well (tolerant F ~0.93 on pairs); most of the lost score is which candidates are emitted (spurious duplicates, unannotated curves, good candidates below thres |
| `stage2_bak_1220.py` | Second stage: keep / drop decision per window candidate (CPU, LightGBM). The first-stage model traces well (tolerant F ~0.93 on pairs); most of the lost score is which candidates are emitted (spurious duplicates, unannotated curves, good candidates below thres |
| `status.sh` | one-glance status: GPU 0, my host process, free RAM, and the tail of a run's logs.   usage: tools/status.sh [run_name] [n_lines] |
| `sub_diff.py` | CPU: sanity comparison of two submission files (same wells): curves per well, points per well, how many wells differ. |
| `sub_pipeline.sh` | CPU: dumps of one first-stage model -> second stage (held-out + training-well candidates, larger model) -> submission file. |
| `thr_eval.sh` | CPU: which threshold should the masks be cut at? env: RUN (run with a pred_fvall dump that carries thr/ sidecars), TAG (early_cv tag) |
| `unscale_dump.py` | CPU: dumps made on s-times enlarged scans (cfg zoom) -> ordinary dumps in the coordinates of the original scan. bash cpu.sh 8 tools/unscale_dump.py <zoomed_dump_dir> <out_dir> [s=2] With s = 2 an original 1600-row window is two model windows. Their candidates  |
| `viz_geo.py` | CPU: where do matched pairs disagree? python tools/viz_geo.py <pred_dir> <table> <col> <tau> <well> <ya> [zoom rows] [scale] Faded scan + annotated points (blue; red where farther than 4 px from every kept prediction) + kept predictions (green; orange where fa |
| `viz_pred.py` | CPU: three panels for one metric window of a held-out well: raw scan / annotation + zone / second-stage decisions. python tools/viz_pred.py <pred_dir> <table.parquet> <col> <tau> <well> <ya> [scale] [rows] Right panel: green = kept and paired, red = kept and N |
| `wait_merge_cv.sh` | wait for every dump folder in MV to be complete (DONE), then run tools/merge_cv.sh with the same environment |
| `wait_then.sh` | wait for a DONE file, then run the three held-out-only evaluations of the distilled model (alone and merged) |
| `x_profile.py` | CPU: prediction quality by x position for scans wider than the largest training crop (2048 px). bash cpu.sh 8 tools/x_profile.py <pred_dir> <table.parquet> <col> <tau> [min_W] Per 512-px bin in x: miss = share of annotated points farther than 4 px from every k |
| `zone_oracle.py` | CPU: upper bound of zone-aware filtering. Emitted candidates are dropped (or clipped) using the TRUE zone. bash cpu.sh 8 tools/zone_oracle.py <pred_dir> [tau] variants: base nothing drop<f> drop a candidate when less than f of its length lies inside the true z |

## `research/eda` (7 scripts)

| Script | What it does |
|---|---|
| `e01_parse_ann.py` | EDA 01: parse train_curves_bXX.csv -> compact per-well npz + per-well / per-curve statistics tables. Outputs (under work/ann): npz/<id>.npz pts int32 (N,2) [x,y] all parts concatenated; part_len int32; part_curve int32; zone float32 (Z,4) wells.parquet one row |
| `e02_oracle.py` | EDA 02: what the metric rewards. Oracle experiments on batch 12 using only the annotation. For every well and every official window: self : GT scored against itself (sanity = 1) + the GT/GT F matrix (bundles: off-diagonal F) dedup : GT with near-duplicate curv |
| `e03_roundtrip.py` | EDA 03: how much score survives the per-row interval representation (the form a mask-based model outputs)? GT curves -> (lo, hi) per row -> polyline -> official metric against the GT, for several degradations: rt1 stride 1, exact intervals thick_erode interval |
| `e05_color.py` | EDA 05: which ink do annotators trace? For RGB wells: colour class of every annotated curve, and how much curve-like coloured ink inside the zone is NOT explained by any annotated curve (a proxy for unannotated curves in the zone). |
| `e06_agree.py` | EDA 06: does the annotation lie on ink? Per annotated curve: share of sampled curve points that fall on (dilated) non-paper pixels. Low values = misregistered or wrong annotation (label noise for training, irreducible loss in validation). Also tries small glob |
| `e07_frames.py` | EDA 07: is the annotation in the image's frame? For every well: share of annotated curve points that fall on ink under four rigid frames - identity, mirrored in x, mirrored in y, rotated by 180 degrees. A well whose annotation fits a flipped / rotated frame cl |
| `viz.py` | Visual checks: raw scan next to the scan with annotated curves (one colour per curve) and zone rectangles. |

## `research/experiments/board_and_forum_readers` (2 scripts)

| Script | What it does |
|---|---|
| `forum/search_ent.py` |  |
| `forum/topic.py` |  |

## `research/experiments/bundle_strands` (48 scripts)

| Script | What it does |
|---|---|
| `color_count.py` | Premise test: does the number of distinct INK COLOURS inside a tight ribbon tell how many curves are annotated there? Held-out wells (rgb / rgba / palette). Tight group = annotated curves whose median distance over common rows is <= 6 px (singletons included a |
| `color_trace.py` | Feasibility: can the strands of an annotated bundle be followed by INK COLOUR at full resolution? For held-out wells, windows with >= 6 annotated curves: strands are grouped into ribbons (median distance <= 24 px); each strand's colour signature is taken under |
| `color_trace2.py` | Feasibility: can the strands of an annotated bundle be followed by INK COLOUR at full resolution? For held-out wells, windows with >= 6 annotated curves: strands are grouped into ribbons (median distance <= 24 px); each strand's colour signature is taken under |
| `early_col_cpu.py` |  |
| `exact_colors.py` | Are bundle regions drawn in a few EXACT colours (digital-born logs)? Per predicted bundle region: non-white pixels, how many distinct RGB values cover 90 / 98 % of them, share of pure-grey ink (grid / black strands) against coloured ink. bash cpu.sh 8 exact_co |
| `fuse_sp.py` | Fusion rule for SPECIALIST strands. In the production rule a member that did not see a candidate counts 0, so a strand that only the first member has (the specialist's) can reach at most 2/6. Variants for clusters whose representative is a specialist strand: f |
| `gap_vis.py` | Are the gaps inside annotated ribbon strands the rows where the strand's own colour is NOT visible? For held-out ribbon strands with a pure colour (taken on rows where the strand is alone): every row of the strand's depth span is either annotated or inside a g |
| `inside_flags.py` | Per candidate of a (merged) dump: does it belong to a predicted bundle region (>= 80 % of its rows inside a usable region)? bash cpu.sh 8 inside_flags.py <pred_dir> <out.parquet> |
| `loss_split.py` | Where do kept candidates inside bundle regions lose F? One-to-one pairs (row-wise, 4 px) of the KEPT candidates (second-stage score >= 0.35) with the annotated strands of each predicted bundle region; the unmatched length of each pair is split into EXTENT (the |
| `mk_crops.py` | Crop list for the ribbon zoom test: held-out windows with >= 6 annotated curves, ribbons = >= 4 strands whose median distance is <= 24 px, region = their extent +- 24 px, at most 330 px wide; up to 3 windows per well. |
| `mk_hybrid.py` | Hybrid score tables for a substituted single pipeline: wells WITHOUT substituted regions take the second-stage scores of the base pipeline (their candidates are bit-identical), so that only treated wells change. python mk_hybrid.py <substituted merged name> <s |
| `mk_ribbon_table.py` | Ribbon crops of ALL labelled wells for the strand specialist: windows with >= 4 annotated curves, ribbons = >= 3 strands whose median distance over >= 100 common rows is <= 24 px; region = their extent +- 24 px, at most 352 px wide. Up to NWIN random windows p |
| `mk_ribbon_table_all.py` | Ribbon crops of ALL labelled wells for the strand specialist: windows with >= 4 annotated curves, ribbons = >= 3 strands whose median distance over >= 100 common rows is <= 24 px; region = their extent +- 24 px, at most 352 px wide. Up to NWIN random windows p |
| `rib_chain.sh` | After the specialist's training: (a) held-out read on the annotated bundle crops, (b) specialist on the predicted |
| `rib_cpu_infer.py` | Early read of the specialist on CPU (the card is busy training it): the same crops and the same reduction as the GPU job `lib/ribbon.main_batched`, one crop at a time, float32. python rib_cpu_infer.py <ckpt> <out_dir> [crops.parquet] |
| `rib_ctrl.sh` | Controlled comparison base (s13s_d10) vs a substituted single pipeline: ONE fold assignment, official metric. |
| `rib_dump.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `rib_dump_v1.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `rib_dump_v2.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `rib_dump_v3.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `rib_dump_v4.py` | Copy of a dump in which, inside every predicted bundle region, the base candidates of the bundle are replaced by the specialist's strands (converted to the base grid: stride-2 cells of the full window). base candidate "of the bundle": >= 80 % of its rows have  |
| `rib_eval.py` | Do the specialist's strands beat the production candidates inside held-out bundles? Geometry only: the annotated strands of every held-out ribbon crop are matched with (a) the candidates of the ordinary full-window dump, (b) the specialist's candidates on the  |
| `rib_pair.py` | Paired per-well comparison of two official-metric result files (same wells): plain and mode-reweighted difference with standard errors; optionally split by wells in which the dump was substituted. python rib_pair.py <a per-well parquet> <b per-well parquet> [< |
| `rib_regions.py` | Bundle regions from PREDICTIONS (what the test set allows): per window, candidates with prob >= PMIN and >= 50 mask rows; two candidates are tied when they share >= 50 mask rows and their median distance there is <= 24 px; a group of >= 3 tied candidates is a  |
| `ribc_chain.sh` | After the COLOUR specialist's training: strands colour by colour (exact-colour regions) + unfiltered strands (the others) |
| `ribc_chain2.sh` | After the COLOUR specialist's training (v2): held-out part first, test later on request. |
| `ribc_gpu_test.sh` | GPU part of the test side: colour-by-colour strands on the predicted TEST regions (one job, one card). |
| `ribc_restA.sh` | Remaining CPU steps of the colour chain, variant A (partner strands from the colour model's own unfiltered pass) |
| `ribc_sub.sh` | Test side of the combined variant F -> submission file. |
| `ribc_test.sh` | Test side of a colour specialist: strands on the predicted TEST regions (colour by colour + unfiltered) -> substituted |
| `ribc_var.sh` | One held-out variant of the colour substitution: dump (options from the environment) -> pipeline -> controlled comparison. |
| `ribc_varB.sh` | Variant B of the colour substitution: unfiltered partner strands (and the fallback for regions without exact colours) |
| `s2_bag.py` | Does bagging the keep/drop model help? Same 5 folds for both: s0 = one fit per fold (production), sbag = mean of NB fits per fold, each on a bootstrap sample of the training WELLS with its own seed. bash cpu.sh 10 s2_bag.py <merged name> [NB=8] |
| `s2_chain.py` | Does the first stage already see something in SOME windows of a curve (e.g. a printed label) that the keep/drop model averages away? Extra features per candidate from the whole chain of its curve: min / max / std of the model prob and of the quality score over |
| `s2_flag.py` | Does the keep/drop model gain from knowing which candidates are specialist strands? Same folds as the controlled comparison; sB = production features, sF = + flag `is_sp` (+ `in_reg`: the window has a substituted region). bash cpu.sh 10 s2_flag.py <merged name |
| `s2_modeout.py` | Does the keep/drop model need training wells of the SAME scan mode? (The rationale for cross-fitted first stages: the model is fitted on 415 held-out wells with only 25 palette and 31 one-bit wells, the test set has 184 + 192.) Same 5 folds; s0 = production (a |
| `s2_tags.py` | Keep/drop model with the export fingerprint of the scan file as features (compression, rows per strip, resolution tags, number of tags, bytes per pixel, how many training wells share the fingerprint). Same folds; s0 production, sG with them. |
| `s2_trf.py` | Keep/drop model with the transplant's side information (did a base candidate of an exact-colour bundle find a colour strand as partner, that strand's prob, their agreement, counts of confident colour strands and base candidates in the region). Same folds as ev |
| `smoke_cpu.py` |  |
| `strand_colors.py` | Exact ink colour of every annotated curve in the windows of the ribbon table: pixels at the annotated centre +-1 px on every annotated row, near-white dropped; modal RGB value, its share of the ink pixels and the runner-up. bash cpu.sh 8 strand_colors.py <ribb |
| `sub_check.py` | Strands inside substituted regions, before / after, against the annotation (row-wise F at 4 px, one-to-one). python sub_check.py <base pred dir> <substituted pred dir> <regions.parquet> [prob min 0.25] |
| `trim_leaks.py` | Leak trimming. The zone is a set of track rectangles (x-extent of the annotated curves of a track, padded ~25 px). A curve of an UNANNOTATED neighbouring track that pokes into such a rectangle is cut there by the metric and counted as a spurious curve; the res |
| `union_test.py` | Colour strands + unfiltered strands, ONE-TO-ONE replacement: every unfiltered strand that pairs with a colour strand (row-wise agreement within TOL px, F >= FMIN, Hungarian) is replaced by it; unfiltered strands without a partner stay (strands the colour pass  |
| `viz_far.py` | Pictures of WHERE a kept bundle candidate is more than 4 px from its paired annotated strand. For the n-th worst region (by far rows): scan x6 with ALL annotated strands (thin grey), one annotated strand (green) and its paired prediction (magenta), around the  |
| `viz_near.py` | Windows where a confidently kept candidate lies on an annotated curve but pairs with F < 0.5, in the interior of the annotated stretch. Picture per case: scan / annotation (green; other annotated curves grey) + this candidate (magenta) + other kept candidates  |
| `viz_rib.py` | Picture of one held-out bundle crop: scan / annotation / production candidates / specialist strands (each strand its own colour), sideways x4, rows r0..r0+nrows. python viz_rib.py <eval parquet> <specialist dir> <rank> <r0> <nrows> <out.png> |
| `viz_well.py` | One window of a held-out well, full width: scan (left) / zone (light yellow), annotated curves (green), kept candidates that pair (blue), kept candidates that never pair anywhere in the well (red), dropped candidates that are annotated (orange). python viz_wel |
| `zs_eval.py` | Zero-shot ribbon zoom test: do strand-level candidates exist? For every held-out ribbon crop, the annotated strands are matched one-to-one (row-wise agreement within 4 px, F >= 0.5) with the candidates of (a) the ordinary full-window dump, (b) the same model o |

## `research/experiments/deep_dive_1210` (141 scripts)

| Script | What it does |
|---|---|
| `L1_metric/l1lib.py` | L1 helpers: the production decode of submission 15 (stage2.well_curves with DEC defaults) re-implemented with candidate identity, so that post-processing variants can be applied per (window, candidate) and scored with the official metric. Nothing under /worksp |
| `L1_metric/l1lib_bak_0902.py` | L1 helpers: the production decode of submission 15 (stage2.well_curves with DEC defaults) re-implemented with candidate identity, so that post-processing variants can be applied per (window, candidate) and scored with the official metric. Nothing under /worksp |
| `L2_lossmap/a10_fuse_vs_d10_win.py` | L2 lens: what did fusion + bundle work change? d10 vs fused ladder per window class (n_g bin), TEST-weighted pts. |
| `L2_lossmap/a11_chain_err.py` | L2 lens: decision errors of submission 15 on b12 by CHAIN class (same curve across windows, column ch of the shared table). FP = kept (f >= 0.35) & paired == 0; FN = not kept & paired == 1 (a dropped pairable candidate). Chain classes: 'never annotated' (paire |
| `L2_lossmap/a12_edge.py` | L2 lens: is the edge-window excess general? Wells with >= 6 scored windows, freak wells excluded; fused and d10. |
| `L2_lossmap/a13_tags.py` | L2 lens: resolution-tagged TIFFs as a further test-composition axis (beyond mode x familiarity). |
| `L2_lossmap/a14_lb.py` | L2 lens: leaderboard snapshot summary (scores and submission counts only; no team names). |
| `L2_lossmap/a15_bestofn.py` | L2 lens: how much can 'best public score out of N submissions' inflate a public board reading? Proxy: our own realistic pipeline versions (per-well b12 official scores in /workspace/scratch/dec/, plain mean 0.905-0.9195, no oracle / in-sample files). 300 test- |
| `L2_lossmap/a16_member_agree.py` | L2 lens: are the fused pipeline's keep/drop errors shared by all five members (redundant ensemble) or split? Counted, labelled candidates of the shared table; member scores p0..p4 (d10 hybrid, d11, d12, g31, e22); fused f. Impact of one error ~ 0.5 / den of it |
| `L2_lossmap/a17_shift.py` | L2 lens: do TEST wells of a (mode x fam) cell behave like the b12 wells of that cell? Label-free per-well statistics of submission 15's candidates (shared tables): share of candidates in the uncertain band 0.1 <= f < 0.9, kept candidates per window, mean f of  |
| `L2_lossmap/a18_thin.py` | L2 lens: share of the predicted test loss resting on (mode x fam) cells with < 10 b12 wells. |
| `L2_lossmap/a19_top30.py` | L2 lens: top-30 b12 wells by TEST-weighted loss with the ladder cause and documented root causes (research log). |
| `L2_lossmap/a1_perwell.py` | L2 lens, item 2: per-well loss of submission 15 on b12 decomposed by mode / familiarity / width / length / zero wells, and per window by number of annotated curves and position (first / last / interior). Exact loss split (geo / miss / spur). |
| `L2_lossmap/a20_se.py` | L2 lens: paired per-well standard errors of the fused - d10 ladder changes (plain, mode-reweighted, test mode x fam). |
| `L2_lossmap/a2_testweight.py` | L2 lens, item 3: test-weighted budget. Count TEST wells per (mode x familiarity bin), reweight b12 per-well scores of submission 15 to that composition, predict the test score, locate the test loss, bootstrap the uncertainty. |
| `L2_lossmap/a3_ladder_cmp.py` | L2 lens, item 1: oracle ladder of submission 15 (fused) vs d10 single model, per mode, plain / mode-reweighted / test (mode x fam) reweighted; per-well paired comparison of every rung. |
| `L2_lossmap/a4_top30.py` | L2 lens, items 4-5: test-weighted loss contribution per b12 well (official per-well score of submission 15, weight = test share of its (mode x fam) cell / b12 wells in the cell), dominant cause per well from the fused oracle ladder, and the blocks (decisions / |
| `L2_lossmap/a5_extra.py` | L2 lens, extra diagnostics: A. per-window loss on the TEST-weighted scale (n_g bins, first/last vs interior, single-curve wells) B. does pseudo-labelled test data transfer familiarity? b12 unfamiliar wells with / without test siblings (same W, mode) C. samplin |
| `L2_lossmap/a6_noise.py` | L2 lens: per-well difference SD between submission 15 and other pipelines (proxy for cross-team board noise). |
| `L2_lossmap/a7_single.py` | L2 lens: single-curve windows (n_g = 1) by what went wrong, and count error n_pred - n_annot, TEST-weighted. |
| `L2_lossmap/a8_count.py` | L2 lens: read count_oracle.parquet - global threshold curve, per-well / per-window best-threshold oracles, count oracle (top n_g by score), against the ladder's base / selection oracle. Plain, mode-reweighted and TEST (mode x fam) weights. |
| `L2_lossmap/a9_blocks_pos.py` | L2 lens: ladder blocks (decisions / tracing / coverage) per window position and per n_g bin on the TEST-weighted scale; and the test-weighted blocks without the 4 misregistered wells (irreducible for every team). |
| `L2_lossmap/common.py` | L2 lens: shared helpers - per-well table of b12 (submission 15) with familiarity / width / length classes, and the same classes for the 1,000 test wells. Familiarity = number of b01-b11 wells with the same (W, mode). |
| `L2_lossmap/count_oracle.py` | L2 lens: COUNT vs IDENTITY oracles on the fused pipeline (submission 15) on b12, ladder machinery (copy of tools/oracle_ladder.py candidate preparation). Per scored window, from the F matrix of all counted candidates: tau_<t> emitted = score >= t (t on a grid) |
| `L2_lossmap/verify/v10_fill.py` | VERIFY calibration basis (L2-F4): the b12 reference of submission 15 is computed WITHOUT the fill rule that the test submission uses. Apply the fill rule (pkg_1208/fill_table.py logic: top candidate of a window with max f in [0.05, 0.35) lifted to 0.36) to the |
| `L2_lossmap/verify/v11_tags_misreg.py` | MISSED-CHECK (L2-F4/F6/F11): is misregistered / off-ink annotation concentrated in resolution-tagged TIFFs (tags 282/283/296)? Uses eda/out/e06_agree.parquet (share of annotated points on ink, all labelled wells) and tiff/tags.parquet. |
| `L2_lossmap/verify/v12_unan_ens.py` | VERIFY L2-F2 nuance: how many unanimous errors are 'unanimous' only because members never proposed the candidate (ens_n < 5, absent member = score 0 = dropped)? Uses the official-path per-well results of v2 for the overall shares; here counts + approx impact. |
| `L2_lossmap/verify/v1_reweight.py` | VERIFY L2-F4/F5/F6: independent recomputation of the test-weighted estimate from raw tables (does not import common.py). Familiarity = number of b01-b11 wells with the same (W, mode). Weight of a b12 well = sum over test cells it represents. |
| `L2_lossmap/verify/v2_member_oracles.py` | VERIFY L2-F2/F3 on the OFFICIAL metric path (stage2.score_with on the fused dump), instead of the 0.5/den approximation. Columns (counted, labelled rows only are changed; others keep f): f production fused score o_all every decision right (paired -> 1, unpaire |
| `L2_lossmap/verify/v3_estimators.py` | VERIFY L2-F4: is the (mode x fam) estimate 'an outlier driven by two wells'? Compare mode-only vs mode x fam5 vs mode x fam2 with all wells, without the 2 most influential wells, without the 4 'misregistered' wells, and without all 5 zero wells. Also: how much |
| `L2_lossmap/verify/v4_labelfree.py` | VERIFY L2-F4 label-free predictor: decompose its test prediction into the mode term and the (unc, dis) term; check whether the test-side (unc, dis) distribution is comparable (test wells are pseudo-labelled training data of the first stage). |
| `L2_lossmap/verify/v5_pseudo_b12.py` | VERIFY L2-F10 premise: are b12 wells pseudo-labelled training wells of the fusion members (transductive like test)? Replicates lib/train.py filter: pw.id in store & clean_frac >= pseudo_min_clean (default 0.5). |
| `L2_lossmap/verify/v6_blocks.py` | VERIFY L2-F7: test-weighted ladder blocks (decisions / tracing / coverage) by mode x fam2, with my own weights (v1), and the same after removing the 4 misregistered wells (weights recomputed). Also L2-F1 paired fused - d10 per block. |
| `L2_lossmap/verify/v7_noise.py` | VERIFY L2-F9: per-well SD of (sub15 - version) over all realistic per-well files in /dec/ (mean 0.85-0.93), test-weighted; SE of a 300-well paired difference. All our versions share labels/second-stage recipe, so this is a LOWER bound for another team. |
| `L2_lossmap/verify/v8_bestofn.py` | VERIFY L2-F9 'best of 66 inflates by at most 0.03 pt': ESTIMATED sensitivity with a Gaussian model. N versions; true scores mu_i ~ N(0, s_mu); public reading = mu_i + e_i, e_i ~ N(0, s_e) (version-specific part of the 300-well draw; s_e = SD of a version's per |
| `L2_lossmap/verify/v9_count_official.py` | VERIFY L2-F3 on the OFFICIAL path: (a) global tau 0.30 / 0.40 vs 0.35; (b) count oracle: in each scored window keep the n_g highest-f COUNTED candidates (n_g = true number of annotated curves), drop the other counted ones; uncounted rows keep f. |
| `L2_lossmap/win_f.py` | L2 lens: per-window EXACT decomposition of the official score of submission 15 (fused pipeline) on b12. Copy of /workspace/scratch/lift/win_decomp.py pointed at the fused dump + fused score `f`, with extra fields. Window loss 1 - S = [ (pairs - sumF) + 0.5 mis |
| `L3_convention/l3_agree.py` | Step 1 of lens L3: do annotators follow a family convention about WHICH curves to trace? For families (same W x mode; also W x mode x TIFF fingerprint) with >= 3 held-out wells: match every labelled chain of well A to its nearest labelled chain in every other  |
| `L3_convention/l3_agree_bins.py` | Agreement of matched chains split by family familiarity (training wells of the family < 20 vs >= 20), from the saved step-1 matches (S3all, labelled references incl. fragments) and also with substantial references (n >= 3). python l3_agree_bins.py <table.parqu |
| `L3_convention/l3_errors.py` | Are the model's whole-chain mistakes family conventions (the matched chains of the other wells of the family carry the TRUE label) or per-well deviations (the matched chains carry the model's decision)? Fused table, S3all matches of step 1 (references: labelle |
| `L3_convention/l3_eval.py` | Official metric for several score columns of one table on one dump directory (copy of tools/dec_eval.py logic, one pool for all columns). Writes per-well scores to /workspace/scratch/dec/L3_<tag>_<col>_0.35.parquet. SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cp |
| `L3_convention/l3_icc.py` | Matching-free test of a family convention: per well, the number and share of its substantial chains (>= 3 labelled windows) that are annotated; how much of the variance between wells is explained by the family (W x mode, and W x mode x TIFF fingerprint)? Intra |
| `L3_convention/l3_kshot.py` | Steps 2-3 of lens L3 on the d10 table (best single model; clean first-stage prob, production second stage = s2). ONE fold assignment for every variant (5-fold GroupKFold over the counted, labelled rows of the d10 table, exactly as in /workspace/scratch/geo/sea |
| `L3_convention/l3_kshot_lfo.py` | LEAVE-FAMILY-OUT version (folds grouped by W x mode). Steps 2-3 of lens L3 on the d10 table (best single model; clean first-stage prob, production second stage = s2). ONE fold assignment for every variant (5-fold GroupKFold over the counted, labelled rows of t |
| `L3_convention/l3_oracle.py` | Upper bounds for family conventions on the d10 table (production s2 = fixed-fold baseline), scored later with the official metric (tools/dec_eval.py). Per chain, the family "convention" = majority over the OTHER wells of the family (W x mode, >= 2 wells) of th |
| `L3_convention/l3_split.py` | Paired per-well differences of the k-shot variants against s2, split by: well has >= 1 other b12 well of its family (features exist) / not (features NaN: refit noise only); unfamiliar (< 20 training wells of W x mode). |
| `L3_convention/l3_strat.py` | Does the family convention carry information about the label BEYOND the model's own score? d10 table, labelled rows, strata of the production score s2. In each stratum: paired share, AUC of the convention (traced share of the matched chains in the other family |
| `L3_convention/l3lib.py` | L3 lens helpers: chain signatures, scan families, cross-well chain matching (CPU, numpy only). A chain = (id, ch): the same curve followed through the windows of one well. Its label y = 1 if it pairs with an annotated curve in >= 50 % of its labelled windows ( |
| `L3_convention/verify/v11_err_base.py` | VERIFY the interpretation of L3-F3 ('wrongly kept curves are types traced in ~77 % of the family's other wells: the annotator deviated'): what is the annotated share of the matched references for ALL target chains (base rate), and for targets by their own labe |
| `L3_convention/verify/v12_trw_modes.py` | Small-family group of v7 by mode, 95 % upper bounds per well, and the 1700_rgb (kx_n extrapolation) split. |
| `L3_convention/verify/v1_pairs.py` | VERIFY L3-F5/F6/F7/F8/F10: independent recomputation of the paired per-well differences from the analyst's per-well official-metric files (my own reweighting code, not rib_pair.py), group splits, and the family-absent penalty. Also: correlation of the per-well |
| `L3_convention/verify/v2_lfo_conf.py` | VERIFY L3-F7: is the 'family-absent penalty' (s_lfo vs s2) really a family effect? Wells WITHOUT another b12 well of their family have their family absent from second-stage training in BOTH designs, so any change there is refit / fold-composition noise. Cross- |
| `L3_convention/verify/v3_counts.py` | VERIFY L3-F9 counts: b12 / test family structure (family = W x mode; familiar = >= 20 training wells b01-b11). |
| `L3_convention/verify/v4_agree.py` | VERIFY L3-F1 (kappa of matched chains) with my own kappa code on the analyst's saved matches, then probe the main blind spot of the design - matching quality: (a) kappa by match-distance bin (does agreement rise steeply as the match gets tighter?) (b) "templat |
| `L3_convention/verify/v5_icc.py` | VERIFY L3-F2: ICC(1) of per-well annotated counts / shares within W x mode families, own implementation (one-way random-effects ANOVA, unbalanced n0), plus a bootstrap CI over families. |
| `L3_convention/verify/v7_trw_kshot.py` | VERIFY the blind spot of L3-F5/F7/F9 (unfamiliar k-shot effect 'unresolved', 19 b12 wells): the same not allowed k-shot label features (L) and allowed first-stage voting (P) in the LEAVE-FAMILY-OUT regime, on the 1,059 training-well dumps of a01r@12k (1,059 we |
| `L3_convention/verify/v8_trw_pairs.py` | Paired per-well analysis of v7_trw_kshot.py (leave-family-out, 1,059 a01r training-well dumps). |
| `L3_convention/verify/v9_omp.py` | VERIFY L3-F11: wall time of ONE production LightGBM fit (fold 0 of the seam_ctrl assignment, d10 table) under the current OMP_WAIT_POLICY (set by the caller), and the predictions' checksum (must not depend on the policy). |
| `L4_stats/common.py` | L4 shared helpers: b12 well table with mode / familiarity, test-like weights, per-well score loading. |
| `L4_stats/inv.py` | L4: inventory of per-well held-out score files in /workspace/scratch/dec (n wells, plain, reweighted). |
| `L4_stats/t1_sd.py` | L4 task 1: per-well SD (test-like weights), SE of the 300-well public mean around the 1,000-well test mean, and SE of pipeline DIFFERENCES on 300 wells, from per-well official held-out scores (dec/*.parquet). |
| `L4_stats/t1b_share.py` | L4: where the variance of the test-mode-reweighted held-out estimate comes from (b12 has 31 1-bit and 25 palette wells carrying 37.6 % of the test weight). |
| `L4_stats/t1c_tail.py` | L4: heavy tail of the per-well score of submission 15 on b12 (how much of the reweighted loss sits in a few wells, and what one catastrophic well does to a 300-well public mean). |
| `L4_stats/t1d_oracle.py` | L4: are the catastrophic wells catastrophic for EVERY pipeline we have? Per-well oracle choice among all distinct pipelines in dec/ + pw/ (official per-well scores on b12) versus submission 15. |
| `L4_stats/t2_sel.py` | L4 task 2: selection inflation of the best public score among N submissions. Non-parametric: per-well held-out vectors of real pipeline variants (b12, official metric), centred per image mode so that all have the SAME true score; a 1,000-well 'test' is drawn f |
| `L4_stats/t2b_teams.py` | L4 task 2b: probability that a competitor's PRIVATE score exceeds ours, given public best scores and submission histories (snapshots), under measured noise levels. Parametric Monte Carlo (Gaussian well-sum noise, CLT on 300 / 700 wells). private_X - private_U  |
| `L4_stats/t2c_need.py` | L4: how much TRUE gain we need to finish ahead of a competitor on the private board with probability p, from the private-gap distributions of t2b_teams.py (Gaussian approximation: mean E_priv_gap, SD sd_priv_gap). |
| `L4_stats/t3_calib.py` | L4 task 3: calibration history (public board vs held-out reweighted), offset stability, and the expected private score of submission 15. Submission numbers are copied from progress/research_log.md (SUBMISSION entries). |
| `L4_stats/t4_lb.py` | L4 task 4: leaderboard forensics over the six public-board snapshots (team names never printed; teams are labelled by their rank on the latest snapshot). Reads the csv inside each snapshot zip (no extraction). |
| `L4_stats/t4b_topk.py` | L4: top-k public scores over time (12-04 and 12-06 from research_log.md lines 31-32 and 1076; the rest from the six snapshot csv files), and per-day rates. |
| `L4_stats/t5_eval.py` | L4 task 5 (heavy, CPU 8 procs): official per-well held-out scores of submission 15's fused pipeline under (a) other thresholds tau and (b) other member weights, from the shared labelled table (best_val_table.parquet, member scores p0..p4 = d10F, d11, d12, g31, |
| `L4_stats/t5_probe.py` | L4 task 5: simulated systematic leaderboard probing on b12 (superpopulation bootstrap: a 300-well 'public' drawn with the test mode mix from the 415 held-out wells; 'true' = what the same choice gives on the whole b12 population with test mode weights = the ex |
| `L4_stats/t5_probe2.py` | L4 task 5 addendum: group-swap probing when B is as good as A on average (centred=True: per-well random swap of the roles of A and B, so both have the same expected score and realistic per-well differences), and the ceiling of ANY public-only well choice betwe |
| `L4_stats/verify/v0_fusemap.py` | map per-well fusion files (fuse/*.parquet) to submissions by their plain / reweighted held-out score |
| `L4_stats/verify/v10_oracle.py` | VERIFY L4-F10: per-well oracle choice among existing (non-label) variants; worst wells under every variant; the TIFF-resolution-tag statement (no analyst script produced it); expected count of catastrophic public wells. |
| `L4_stats/verify/v10b_cells.py` | Implied level of submission 15 on the TEST composition under different post-stratifications of b12: mode; mode x familiarity (>= 20 training wells of the same width+mode); mode x has_res (TIFF resolution tag); mode x fam x has_res. Cells missing in b12 fall ba |
| `L4_stats/verify/v10c_boundary.py` | exact best score of the 7 worst b12 wells over all non-label variants (dec/ before 12-10 + best15 + pw/), as in t1d_oracle |
| `L4_stats/verify/v1_sd.py` | VERIFY L4-F1 / F9 / F10-tail: independent recomputation (no import of the analyst's common.py) of - per-well SD of submission 15 under test-mode weights, SE(public-test), SE(public-private), SE(private-test) - per-well SD of paired differences for a few pairs, |
| `L4_stats/verify/v2_sel.py` | VERIFY L4-F2: selection inflation of the best public score of N equal-true-score files. Independent code: (1) pairwise per-well SD of the analyst's families under the test-mode mixture; (2) the exact Gaussian answer for exchangeable files, E[excess vs private] |
| `L4_stats/verify/v3_lb.py` | VERIFY L4-F3 (trajectory) and L4-F8 (board movement) from the raw snapshot files. Team names are never read into the output; teams are labelled by their rank on the latest snapshot. Rank-0 rows (non-ranked entries) are dropped. |
| `L4_stats/verify/v4_teams.py` | VERIFY L4-F3 / F4: the leader's true lead and our private rank odds. (1) reproduce the analyst's flat-prior numbers for the leader with independent code; (2) cross-team winner's curse: if all 14 other top-15 teams were EXACTLY as good as us, how often does the |
| `L4_stats/verify/v5_calib.py` | VERIFY L4-F5 / F6: calibration history. Board and held-out numbers copied from research_log.md (checked line by line: 531-560, 796-845, 946-1010, 1291-1296, 1536-1545, 1597, 1697-1699, 2185-2200, 2464, 2613-2625, 2802-2812, 2938-2966). New here: (1) the expect |
| `L4_stats/verify/v6_b12sel.py` | MISSED ITEM (validation-side selection): how optimistic is the held-out reweighted score of a pipeline that was picked as the best of several variants ON b12? Bootstrap optimism (Efron): resample the 415 wells (within mode), pick the best variant on the resamp |
| `L4_stats/verify/v7_probe.py` | VERIFY L4-F7: (1) the threshold / weight variants in pw/ reproduce submission 15 at 0.35 / 2:1:1:1:1; (2) oracle per-mode best threshold / weighting vs current (b12, test-mode weighted); (3) public-only probing of per-mode knobs (fresh code, superpopulation bo |
| `L4_stats/verify/v7b_tail.py` | Tail of the public gain of group-swap probing (equal-quality independent second pipeline = e01 vs sub15 per-well differences with random role swap), public/private drawn independently, board rounded to 4 decimals; also with B weaker by 0.2 pt (shift of B's per |
| `L6_audit/cfg_scan.py` | L6 audit: which first-stage hyperparameters were ever varied? Scans runs/*/cfg.json (read-only). |
| `L6_audit/draw_share.py` | L6 audit: what share of the training draws went to pseudo-labelled (test / held-out) wells in the self-training runs, per mode, with the production sampler (data.mode_weights over the combined table, blend 0.7)? Also: how many crops each well saw. Reads wells  |
| `L6_audit/gpu_hours.py` | L6 audit: GPU-hours used per run (training + inference dumps) from run logs. Training: absolute unix timestamps in runs/<run>/watch.jsonl (sampled every 30 s); segments split at gaps > 10 min. GPU id from the 'preflight' lines of train.log (one per launch, in  |
| `L6_audit/ledger.py` | L6 audit: ledger of the major experiments in research_log.md (line refs = research_log.md line numbers). Columns: id, date, lever, hypothesis, expected (pt, as stated in the log or 'not stated'), measured (pt, reweighted unless noted, +- SE), harness, MDE80 (p |
| `L6_audit/neff.py` | L6 audit: effective sample size of the test-mode-reweighted b12 estimator, and board-level resolution (300 public wells drawn with the test mode mix), from the per-well scores of submission 15 and paired differences. |
| `L6_audit/occupancy.py` | L6 audit: per-card occupancy (union of job intervals) inside the GPU grant windows recorded in research_log.md. Grant windows (UTC) transcribed from the log (line refs in comments). Jobs from gpu_segments.csv (gpu_hours.py) plus three GPU jobs without run logs |
| `L6_audit/outcome.py` | L6 audit: GPU-hours (training + dumps, from gpu_segments.csv) split by what became of them. |
| `L6_audit/power.py` | L6 audit: statistical power of the b12 harness, measured from existing per-well official scores. For pairs of per-well result files (official metric, same 415 held-out wells) compute the paired difference, its per-well SD, SE (plain and test-mode-reweighted) a |
| `L6_audit/st_history.py` | L6 audit: like-for-like paired reads of the self-training lever across its history (existing per-well official scores in /workspace/scratch/dec/, same 415 held-out wells, own second stage per pipeline). Prints plain and reweighted paired difference +- SE, the  |
| `L6_audit/verify/v_bw.py` | Verifier: per-mode means of every single pipeline and of submission 15 on b12 (1-bit wells in particular), and the paired difference of submission 15 against the best supervised single on 1-bit wells. |
| `L6_audit/verify/v_c08.py` | Verifier: c07_sc / c08_scbw / c03_long single pipelines (chk1 harness, 12-07), raw (prob@0.6) and with second stage (s2@0.35), paired per well by group. Reads per-well official scores written by dec_eval (tags L6v_chk1_*). |
| `L6_audit/verify/v_c08_mix.py` | Verifier: c08_scbw vs c07_sc / c03_long under test-like reweightings of b12: (a) mode only (production), (b) mode x familiarity bin (familiarity = training wells with the same (W, mode); test computed against all training wells), (c) width group. Paired per-we |
| `L6_audit/verify/v_generic_ft.py` | Verifier: is c08_scbw's unfamiliar / narrow-scan gain specific to its 1-bit/gray rendering, or do all short fine-tunes of c03_long show it? Paired against c03_long (12-07 harnesses: single_* and chk1_*), groups unfamiliar (<20 same-(W,mode) training wells), W< |
| `L6_audit/verify/v_gpu.py` | Verifier: GPU-hours of training from train.log '=== done at step N, Ts' lines (independent of watch.jsonl), and dump hours from predict.log; compare to the analyst's gpu_segments.csv. |
| `L6_audit/verify/v_pairs.py` | Verifier: extra paired reads on existing per-well official scores (dec/*.parquet): ConvNeXt-B vs S at matched training budget, self-training lineage reads with the 1-bit group vs the ORIGINAL supervised parent, and d10 vs c03. |
| `L6_audit/verify/v_st_dose.py` | Verifier: self-training reads on ONE harness (production single pipelines runs/merged/s1Xs_*, own second stage, re-scored by dec_eval with tags L6v_s1Xs_*). Parent/grandparent reads for every long (13-15k) run, short-vs-long dose comparisons, and the e21/e22/g |
| `L7_external/m0_lb_history.py` | L7 / M0: score / submission-count history of the current public top 12 across stored leaderboard snapshots (no names printed). |
| `L7_external/m1_prior_shift.py` | L7 / M1: calibration and prior shift (Saerens-Latinne-Decaestecker 2002 EM) of the fused keep/drop score f, held-out b12 (labels) vs the 1,000 test wells (no labels). Light CPU script (pandas only). Strata: scan mode x template familiarity (# b01-b11 training  |
| `L7_external/m2_em_table.py` | L7 / M2: transductive label-shift adjustment (Saerens et al. 2002 EM) of the fused out-of-fold score f, per WELL and per (WELL, TRACK), on the 415 held-out wells. No labels are used to build the adjusted scores (only f of the well's own candidates), so the sam |
| `L7_external/m3_lb_noise.py` | L7 / M3: how large can a PUBLIC-board gap between two pipelines be by the luck of the 300-well public draw? Uses per-well official scores on the 415 held-out wells of several of our own pipelines (dec/*.parquet, column s), mode-reweighted to the test mix by re |
| `L7_external/m4_xwell_table.py` | L7 / M4: set-level (transductive) consistency across wells of the same scan family, without labels. For every candidate, find look-alike candidates (same width+mode family, OTHER wells; similar x position, ink colour, stroke width, wiggle) and blend the candid |
| `L7_external/m5_expected_errors.py` | L7 / M5: unlabeled estimate of keep/drop decision errors per well on TEST vs b12, by stratum, from the calibrated fused score f (M1 showed f is calibrated per stratum on b12). Expected wrong decisions per candidate at tau 0.35: f if f < 0.35 (dropped, annotate |
| `L7_external/m5c_family_cover.py` | L7 / M5c: share of test wells by how many b12 (held-out, second-stage training) wells share their (mode, width) family. |
| `L7_external/verify/v0_pairs.py` | Verify L7 F2/F3 paired numbers: compare analyst per-well files vs shared best15 baseline; recompute paired diffs independently. |
| `L7_external/verify/v1_f4.py` | Verify L7-F4 (validation blind spot). Independent re-derivation: (1) test-well coverage by (mode, width) families in b12 / b01-b11 (own code, cross-checked against data.wells_table modes); (2) share of the test's unlabeled expected keep/drop error in poorly co |
| `L7_external/verify/v2_lb.py` | Verify L7-F5/F6 from the stored leaderboard snapshots (no names printed). (a) history of the current top-12 (score / submissions / member count) across snapshots; (b) teams >= 0.90 now; (c) leader's jump: was it a team merge (member count change)? (d) noise: c |
| `L7_external/verify/v3_xwell.py` | Verify L7-F3 (cross-well look-alike smoothing). Re-implements f_nb with the analyst's design (same features/scales, same-family other-well kNN, Gaussian weights) in vectorised form, then: (a) AUCs of f, f_nb, blend on counted labelled rows; (b) a STRONGER test |
| `L7_external/verify/v4_em.py` | Verify L7-F2 (Saerens EM label-shift per well / per (well, track)). (a) independent regeneration of the analyst's adjusted columns (must match m2_em_table.parquet); (b) label-based check on counted labelled rows: wrong decisions at 0.35 and log-loss, f vs adju |
| `L7_external/verify/v6_calib.py` | Verify the calibration statements in L7-F4: per-stratum mean f vs paired rate on counted labelled b12 rows; reliability at both extremes; expected vs realised wrong decisions; uncertain-band shares b12 vs test. |
| `L7_external/verify/v7_boot.py` | Well-level bootstrap of the b12 side of two L7-F4 comparisons: (i) expected wrong decisions per window, b12 reweighted to the test mode x familiarity mix (analyst 0.404 vs test 0.433); (ii) uncertain-band share in bw-unfamiliar (10 wells) and palette-familiar  |
| `L8_testside/board_noise.py` | L8: how noisy is a 300-well public board for the DIFFERENCE between two pipelines? Per-well score differences of pairs of our own pipelines on b12 (official per-well scores in /workspace/scratch/dec/), their SD, and the implied SD of (a) the public-minus-full- |
| `L8_testside/calib_mode.py` | L8: second-stage calibration on b12 by group (scanned / rgb-rgba x familiar / unfamiliar): share of counted candidates that pair, per fused-score bin; kept precision vs mean score; dropped candidates that were annotated. Light job. |
| `L8_testside/cellrew.py` | L8: b12 per-well scores re-weighted to the TEST mix of (mode x familiarity) cells, for submission 15's pipeline and the d10 single pipeline, against their public-board scores. Light job. |
| `L8_testside/copies.py` | L8: "duplicated layout" scans (the same log printed twice side by side): candidate pairs in one window with the same shape statistics (x_std, jitter, length, row span) and a large x offset. Per well share of candidates with such a copy partner; on b12: which c |
| `L8_testside/dr_cells.py` | L8: stratified doubly-robust estimate of the TEST mean of submission 15: per cell (mode x familiarity group) the mean predicted test score + the mean OUT-OF-FOLD residual (actual - predicted) of the b12 wells of that cell (shrunk towards the global residual wh |
| `L8_testside/fam_errors.py` | L8: error structure of the b12 wells of weak families (kept count vs annotated count per scored window, kept precision, annotated candidates dropped, pair F) and the annotators' per-window counts in the training wells of rgb_1650 / rgb_1700 against our kept co |
| `L8_testside/family_counts.py` | L8: how many curves does the annotator trace per scored window, per scan family (width, mode)? From the cached curve table of the TRAINING wells (b01-b11; y-range overlap of each annotated curve with each 1,600-row window, curves mostly in the zone). Validated |
| `L8_testside/family_test.py` | L8: the test set through our own predictions, aggregated by scan family (width, mode), familiarity and mode; where the PREDICTED test loss sits and whether b12 represents it; kept-count diagnostics against the annotators' typical count per family (training wel |
| `L8_testside/famresid.py` | L8: unlabelled statistics of b12 vs test by (mode x familiarity) cell; b12 families (>= 5 wells): out-of-fold residual of the per-well predictor and the implied hidden test loss. Light job. |
| `L8_testside/flags.py` | L8: test-side failure flags (unlabelled) - how often each fires on b12 and on test (overall and by cell), and what flagged b12 wells score. Light job. |
| `L8_testside/member_spread.py` | L8: member spread (std of p0..p4) at the same fused score, b12 (OOF second stages) vs test (final fits). Light job. |
| `L8_testside/predict_wells.py` | L8: per-well score predictor from UNLABELLED statistics (wellstats_*.parquet), fitted on b12 (target = submission 15's official per-well score), cross-validated with repeated 5-fold over wells; extrapolation checks (fit on familiar -> predict unfamiliar; fit o |
| `L8_testside/robust_pred.py` | L8: robustness of the predicted TEST mean to the feature set (ridge, alpha 50; 10 x 5-fold OOF on b12). Light job. |
| `L8_testside/support.py` | L8: does b12 cover the test set in the space of our own unlabelled per-well statistics? Same-mode k-nearest b12 neighbours (standardised features): out-of-support share (distance to the 5th neighbour above the 95th percentile of the b12 leave-one-out distances |
| `L8_testside/verify/v1_estimates.py` | VERIFY L8-1: independent re-derivation of the full-test-mean estimates of submission 15. (A) spot-check the analyst's per-well statistics against a recomputation from the shared tables; (B) mode and mode x familiarity reweighting from scratch (own familiarity  |
| `L8_testside/verify/v2_ladder_cells.py` | VERIFY L8-4: is the deficit of scanned / unfamiliar wells 'coverage, tracing and zero-score wells, not keep/drop'? Uses the oracle ladder of the FUSED pipeline (submission 15, f >= 0.35) already computed by lens L2 (/workspace/scratch/diag/L2_lossmap/ladder_f/ |
| `L8_testside/verify/v3_misc.py` | VERIFY L8-2 / L8-5 / L8-6 / L8-7 / L8-8 / L8-9 / L8-10 (light job). L8-2: family / b12-coverage counts from scratch. L8-5: agreement files - how many wells actually differ, concentration, Spearman with predicted loss. L8-6: family-mean count ratio vs true rati |
| `L8_testside/verify/v4_support.py` | VERIFY L8-3 (and a missed L8-6 variant), light job. (1) Null rate of the analyst's out-of-support test (5th same-mode b12 neighbour beyond the 95th percentile of the b12 leave-one-out distances) when the reference set has only 31 (bw) / 25 (pal) / 30 (rgba) we |
| `L8_testside/verify/v5_testmix.py` | VERIFY (light): (a) oracle-ladder gains of the fused pipeline re-weighted to the TEST mix of mode x familiarity cells (what the analyst's bleed map lacks: which ERROR CLASS holds the test-side loss), with a well bootstrap; (b) L8-4 numbers: worst-10 % loss sha |
| `L8_testside/verify/v6_hybrid_dr.py` | VERIFY L8-1 (light): hybrid stratified DR. Test wells whose family HAS b12 wells get the b12 OOF residual of random KFold (family seen, as for the final predictor); test wells whose family has NO b12 well get the residual of GroupKFold by family (family unseen |
| `L8_testside/verify/v7_paired_cell.py` | VERIFY the q5 claim 'b12's SE for the scanned-unfamiliar cell mean is 7-9 pt, so no scanned-specific lever can be validated on it' (light). What matters for validating a lever is the SE of a PAIRED per-well difference on the same wells, not the SE of the cell  |
| `L8_testside/verify/v8_offset_diff.py` | VERIFY the q4 reading 'the positive offset grew from d10 (+0.14..+0.28) to the fusion (+0.31..+0.45): the fusion gained more on the public 300 than b12 predicts' (light). Noise of the DIFFERENCE of the two offsets = paired b12 bootstrap of the cell-reweighted  |
| `L8_testside/verify/v9_ladder_wells.py` | VERIFY robustness of the ladder decomposition (light): per-well oracle gains in the scanned cells - is the keep/drop (selection, +dropped) part of the scanned deficit carried by one or two wells? Leave-top-wells-out recomputation. |
| `L8_testside/view.py` | L8: render one 1,600-row window of a test well with every candidate of submission 15's dump drawn on it (green = kept, f >= 0.35; red = dropped; label = f), downscaled. python view.py <id> <window index or -1 = middle> <out.png> |
| `L8_testside/wellstats.py` | L8: per-well UNLABELLED statistics of submission 15's pipeline (fused score f, member scores p0..p4, candidate features) for the 415 held-out wells (b12) and the 1,000 test wells. Labels are never used here (except copied through for b12: the per-well official |
| `shared/build_shared.sh` | Shared artifacts for the 12-10 deep dive: the CURRENT best pipeline (submission 15 = s24_fuse5g: five-model fusion |

## `research/experiments/early_tests` (12 scripts)

| Script | What it does |
|---|---|
| `lib_backup_1310/data.py` | Training / validation data: crops of the scans with every annotated curve as per-row intervals. A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows: img uint8 (H, W, 3) white padded lohi float32 (K, H, 2) per- |
| `lib_backup_1310/geom.py` | Curve geometry: annotated polylines <-> per-row intervals (the natural form of a curve x(y)). A curve is a function x(y). For an integer row r the curve covers the x-interval swept between y = r-0.5 and y = r+0.5: lo[r] <= x <= hi[r]. Rows where the curve is a |
| `lib_backup_1310/guard.py` | Resource guard shared by every job (CPU and GPU). Rules enforced here (cluster policy): * a job uses at most MAX_CORES (10) CPU cores -> affinity mask on the calling thread (inherited by threads / forked children created afterwards) + BLAS/OMP/torch thread cap |
| `lib_backup_1310/imio.py` | Image access for the well-log scans. The TIFFs come in several encodings (RGB / RGBA / palette / gray / 1-bit, LZW / CCITT / ...), all stripped. `read_rows(path, y0, y1)` decodes only the strips that cover the requested rows and always returns RGB uint8. `read |
| `lib_backup_1310/infer.py` | Inference: scan -> metric windows -> CurveFormer -> per-window curve candidates (dumped) -> polylines. GPU stage (`predict_wells`, runs as a job in the GPU host process): for every 1600-row metric window of a well the model sees the window plus `pad` rows of c |
| `lib_backup_1310/loss.py` | Set loss for CurveFormer: Hungarian matching of queries to annotated curves, zone-aware. Only the evaluation zone carries supervision: * mask losses are computed on zone pixels only (outside it real curves exist but nobody annotated them); * an unmatched query |
| `lib_backup_1310/model.py` | CurveFormer: set prediction of curves as instance masks (one query = one curve). backbone (timm, strides 4..32) + a shallow full-resolution stem (stride 2) neck: transformer encoder on C5, FPN top-down -> P3, P4, P5 (memory of the decoder), mask features at st |
| `lib_backup_1310/mt.py` | Metric helpers: the official metric module + per-window diagnostics built on its own internals. Everything here calls the organisers' code for sampling / clipping / matching, so the numbers are the official numbers; the extra functions only expose the intermed |
| `lib_backup_1310/probe.py` | GPU probe: peak memory and speed of train / inference steps at several input sizes (synthetic input). Used before a real run to size batches under the shared-GPU memory cap. |
| `lib_backup_1310/store.py` | Chunked, zstd-compressed RGB store with random row access (one file per scan). Layout: b"RGZ1" / H, W, C, CH, n (int64 x5) / offsets (int64 x (n+1), relative to the data start) / chunk bytes ... Every chunk holds CH rows (the last one fewer) of the (H, W, 3) u |
| `lib_backup_1310/targets.py` | GPU-side targets and augmentation. rasterize(lohi, H, W) per-curve masks from per-row intervals (a curve is the set of pixels lo[y]-hw <= x <= hi[y]+hw, dilated by `vdil` rows so that horizontal sweeps are as thick as vertical strokes) zone_mask(zone, nz, H, W |
| `lib_backup_1310/train.py` | Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so: * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA); * all logging goes to files in the run d |

## `research/experiments/final_two_days` (359 scripts)

| Script | What it does |
|---|---|
| `agree_tab.py` |  |
| `alt_go.sh` | bash alt_go.sh <tag> '<alt json>' [K]   -> one variant on 8 cores; result line in fx/alt_<tag>.log |
| `alt_sel.py` | selector of alternative runs: out-of-fold (5 folds by well) regression of the true net effect per unit; prints the first-order value of rules; writes accepted runs. alt_sel.py <table dir> <out dir> [test table dir] [test out dir] |
| `alt_side.py` | 12-19: alternative paths of every kept held-out candidate (production per-mode frame): for each source model the candidate that traces the same curve (one-to-one, row-wise F >= 0.5) -> <out>/<wid>.npz: ya, k, lo [n, J, R], hi [n, J, R] (int16, -1 = absent), jp |
| `alt_side2.py` | 12-20: SECOND-CHOICE paths: for each source model the candidate that is NOT the curve's own partner (alt_side.py) but shares at least MINC rows with it and leaves it elsewhere. 12-19: alternative paths of every kept held-out candidate (production per-mode fram |
| `alt_tab.py` | 12-19: table of ALTERNATIVE RUNS (stretches where a source model traces a kept curve differently, or where the kept curve has no row), with features and, on held-out wells, the true first-order effect of adding the run to the curve. alt_tab.py <val/test> <out  |
| `alt_tab_z1.py` | 12-19: table of ALTERNATIVE RUNS (stretches where a source model traces a kept curve differently, or where the kept curve has no row), with features and, on held-out wells, the true first-order effect of adding the run to the curve. alt_tab.py <val/test> <out  |
| `alt_test.sh` | test-side sidecar of alternative paths (12 sources), flagged repeated-track wells excluded |
| `alt_var.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0315.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0430.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0442.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0513.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0925.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `alt_var_bak0950.py` | 12-19: variants of the production stroke frame with ALTERNATIVE PATHS added to the kept curves as extra parts of the same curve. Spec = production spec + "alt": {"src": [source indices], "smin": sources that must agree on the alternative, "dmin": cells between |
| `b12frame.sh` | b12frame.sh <package run name> <tag> [K] [tau json]   held-out wells in the full frame (strokes, fill, joins, split edges) with the tables of a package run |
| `batch1.sh` | 12-19 batch 1: decode / hedge variants under the production strokes (per-mode frame, b12, official metric) |
| `batch2.sh` | 12-19 batch 2: isolated-row strokes; member-union / member-intersection geometry under the production strokes (b12) |
| `batch3.sh` | 12-19 batch 3: where does test adaptation help? per-mode table choice under the production strokes (b12) |
| `batch4.sh` | 12-19 batch 4: stroke rows by width band (read per scan type), under the production configuration (b12, K3.5 j256, per-mode tables) |
| `blend.py` | own keep/drop model M of every production member against the large x09 model B at the same candidates, and their averages in log-odds (b12, out of fold, wells weighted equally) |
| `brk/breaks.py` | kept curves that reach the border of a window while nothing is kept on the other side at the same place: what does the annotation say there? breaks.py (held-out frame) |
| `brk/ext.py` | kept curve reaches the border, nothing kept next door: is an annotated curve there for >= 50 px? by presence in the 16 margin rows, own score, score of the best candidate next door. ext.py <val/test> |
| `brk/feat.py` | continuity of every fused candidate across the window borders: feat.py <val/test> <out dir> -> <wid>.npz: key (ya, k), X (COLS) |
| `brk/learn.py` | correction of the fused keep score by continuity across window borders; out of fold by well; value against score >= .35 |
| `brk/partial.py` | matched curve-windows with base precision < .85: where are the rows off the annotation, and do the neighbour windows' scores point to that end? |
| `brk/short_gt.py` | short annotated appearances (50-400 px inside a window) that we miss: do they touch the window border, is the same curve kept next door, what candidates exist? |
| `build_alt.py` | 12-19: build_test.py with alt_var's options ("alt", "sag") active. build_alt.py '<spec json>' <out dir> env as build_test.py + ALTDIR, ALT_SKIP |
| `build_cb.sh` | bash build_cb.sh <out name> '<extra spec fields>' [K]   test file: production per-mode frame + options + gated single-copy override of the 24 flagged wells |
| `build_sh.sh` | sharded parallel test build (3 x 9 processes):  bash build_sh.sh <out name> '<extra spec fields>' <K> |
| `build_sh_bak0540.sh` | sharded parallel test build (3 x 9 processes):  bash build_sh.sh <out name> '<extra spec fields>' <K> |
| `bundthr.py` | official score on the unseen wells with another keep threshold for dense bundles (>= NB candidates with f >= 0.25 in one track of the window) of given scan types. bundthr.py |
| `bymode.py` | paired comparison of per-well score tables by scan type. bymode.py <label> <table a> <table b> [more pairs a b ...] (tables of several batches of one comparison are pooled) |
| `calib_shift.py` | 12-19: does test-time adaptation make the first stage more confident on the wells it adapted on (test) than on wells it never saw (b12)? Per well: candidates with first-stage prob >= 0.05: mean prob, share in (0.2, 0.8), share >= 0.9, count per window; parent  |
| `candlist.py` |  |
| `cb2run.sh` | cb2run.sh <tag> <accepted second-choice dir or none> [extra json]   present best (split edges) + second-choice stretches |
| `cb3run.sh` | cb2run.sh <tag> <accepted second-choice dir or none> [extra json]   present best (split edges) + second-choice stretches |
| `cbrun.sh` | cbrun.sh <tag> <thr> <m> <lim> [strip dir]   split treatment in the full method with strokes |
| `cbrun3.sh` | cbrun.sh <tag> <thr> <m> <lim> [strip dir]   split treatment in the full method with strokes |
| `cen_an.py` |  |
| `censheet.sh` | censheet.sh <tag of the frame> <out png> <cols> <rows per tile> <wid> ... |
| `census.py` | failure census of a labelled frame (env SOL_PATH, G1_PRED, G1_TABLE, G1_COL as in frame_strips.sh): census.py <out parquet> [i/n] per well: official score of the plain decode, loss by type, best constant shift of the annotation (label defect), share of the ann |
| `census_all.sh` |  |
| `cleanown.py` | would the members' own models (25 % of the score) be worth refitting without the four misplaced wells? six clean own models, averaged, at x09's candidates of b09-b11, alone and in the 75 / 25 blend |
| `cmp_res.py` |  |
| `comb_dbg.py` |  |
| `comb_test.py` |  |
| `comb_why.py` | which curves beyond a strip border still count as spurious after the split, and the depth of the true zone edge relative to our cut |
| `conf_side.py` | 12-19: per-row mask confidence of ONE source model for every kept held-out candidate (production per-mode frame): the source candidate that traces the same curve (one-to-one, F >= 0.5); rows where it runs > 1.5 cells from the kept path get 0. conf_side.py <dum |
| `conq.sh` |  |
| `cover.py` | annotated points of matched curves that the present curve (with its accepted fills) does not reach: are they reached by the matched path of a source model, by ANY OTHER candidate of a source model, by a dropped candidate of the fusion, by another kept curve, o |
| `csvmd5.py` |  |
| `curverep.py` | repeated tracks found through the traced curves: pairs of kept curves of one window with the same shape at a constant sideways offset; offset constant over the well -> candidate for a scan that shows a track twice. curverep.py |
| `cvx_b12.sh` |  |
| `cvx_run.sh` | bash cvx_run.sh <name> <judged frame> <extra frame>    keep/drop model with and without further wells, judged out of fold on the first frame |
| `decomp_pm.sh` |  |
| `depth.py` | spurious curves of the current full frame whose body lies outside the annotated zone: how far do they reach into it, and what are they worth? depth.py '<spec>' |
| `distdist.py` | Distance distribution of the misses inside pairs (stroke-free j256 frame, b12): predicted points -> paired annotation (precision side) and annotation points -> paired prediction (recall side), in px bands beyond the 4 px tolerance; weighted as the metric weigh |
| `distdist2.py` | Distance distribution of the misses inside pairs (stroke-free j256 frame, b12): predicted points -> paired annotation (precision side) and annotation points -> paired prediction (recall side), in px bands beyond the 4 px tolerance; weighted as the metric weigh |
| `dupchain.py` | 12-19: coincident annotated curves (dup-oracle cases) by GT-curve history through the well: is the missed annotation paired in OTHER windows of the well (-> the two curves separate somewhere: detectable by chain logic) or never? Stroke-free j256 frame, per-mod |
| `dupl/bundle.py` | size of the largest bundle of annotated curves (linked when F(4 px) >= .6) per window, labelled wells with >= 4 annotated curves: PARTS=.. bundle.py |
| `dupl/cnt.py` | held-out wells of the 1,700 px layout: annotated and kept curves per window in every zone column, with candidate scores and the matched state |
| `dupl/cnt_an.py` |  |
| `dupl/cue.py` |  |
| `dupl/head.py` | crops of the scans: head.py <out> <wid:y0:rows:x0:x1[:scale]> ... |
| `dupl/keys.py` |  |
| `dupl/look.py` | annotated curves that lie on another annotated curve: per well the pairs, their share of windows, and what our candidates look like there |
| `dupl/pairs.py` | exact doubles among the annotated sector curves of every labelled well of the family (annotation only): pairs.py <i/n> |
| `dupl/pairs_an.py` |  |
| `dupl/pbun.py` | largest bundle of our own candidates per window (paths within 3 px on common rows): pbun.py <val/test> -> fx/dupl/pbun_<kind>.parquet: id, ya, kept curves, kept in the bundle, scores of the bundle's candidates, x |
| `dupl/pbun_an.py` |  |
| `dupl/sig_an.py` |  |
| `dupl/sig_b.py` | the first section only: pieces that overlap in depth -> use pairs table to know the section; simple proxy: the K longest-alone curves |
| `dupl/spread.py` | where the sector bundle spreads most: spread.py <out> <n rows> <scale> <wid> ... left raw, right raw + annotated curves (one colour each, numbered by x order) |
| `dupl/style.py` | style census of the sector bundle: for every annotated curve of the track the ink under its path on rows where every other curve is > ISO px away; and the exact-duplicate pairs. style.py <wid> ... |
| `dupl/style2.py` | style signature of every annotated sector curve from 8 sampled blocks of rows, all labelled wells of the family: style2.py <i/n> [ids file] |
| `dupl/tracks.py` | annotated curves per zone column (track) and window for the wells with many curves: table id, part, ya, col x0, x1, n curves whose median x lies in the column, n coinciding |
| `dupscan.py` | test scans that show the same log as a labelled scan: candidate pairs by size (equal width and height, or the same size ratio = another resolution), verified on the ink of 8 stripes with a free vertical shift |
| `dupscan_2.sh` |  |
| `edge_lc.py` | learning curve of the edge selector: value on the 1,499 new wells (out of fold), trained on a share of the other new wells + b12; 2 repeats |
| `edge_lc.sh` |  |
| `edge_pool_files.py` | half of every strip's p is replaced by the mean p of the same track edge over the well (same side, cut positions within 8 px chain, weighted by strip length). edge_pool_files.py <table dir> <p dir> <out dir> |
| `edgemiss.py` | edge selector on the 1,499 new wells (out of fold): per well the value of perfect decisions, of the present ones, and what the missed strips look like |
| `edgepool.py` | edge selector: window-wise p against p pooled over the well for the same track edge (same side, cut within 12 px). value = first-order points of leaving flagged strips out (out of fold) |
| `edgepool2.py` | second step of the edge selector: LightGBM on (own p, pooled p statistics of the same track edge over the well, the same for the other curves) -> value out of fold on both sets |
| `either_or.py` | 12-19: pairs of doubtful candidates and the annotator's joint choice (labels: the metric's own matching when every candidate with f >= 0.15 is offered). either_or.py <i/n> -> fx/eo_<i>.parquet |
| `emptytrk.py` | annotated curves that lie where none of our kept curves runs (window by window): loss per well, and the best left-out candidate there (its score f, its F). emptytrk.py <out> |
| `emu.py` | replay of the production situation on unseen batches: a member whose own keep/drop model M knows b12 only (as in production, with the misplaced wells), and a donor of the same recipe with ~1,500 further unseen wells. target = the member's candidates on the bat |
| `emuc.py` | value of the third sibling's wells (x03: 900 test-like wells of b01-b05) for the pooled keep / drop model, on batches the target member never saw. emuc.py <target x06/x09> <without/with> [trees eta] without = as version B in the replay (both siblings on b12 +  |
| `emucsc.py` | official scores of emuc.py's variants. emucsc.py <target> <variant> |
| `emucsc_base.sh` |  |
| `emucsc_with.sh` |  |
| `emux.sh` |  |
| `emuxsc.py` | official stroke-free scores of the replay (fx/emux/<member>.parquet) on the member's unseen batches. emuxsc.py <member> <column> |
| `emuxsc2.py` | official stroke-free scores of the replay (fx/emux/<member>.parquet) on the member's unseen batches. emuxsc.py <member> <column> |
| `emuxsc2.sh` |  |
| `et_2.sh` |  |
| `evtwo.py` | one-pass against two-pass scores at the production members' b12 candidates (out of fold). evtwo.py <pool with one pass> <pool with two passes> |
| `excl.py` |  |
| `excl2.py` |  |
| `expS.py` | expected score of every well from our own keep/drop scores: expS.py <val/test> -> fx/expS_<kind>.parquet (id, nw, kept/window, E[S], share of empty windows, sum of doubt) |
| `fastbuild.py` | 12-19: parallel version of build_test.py's writing stage (same wells, same JSON, same checks): every worker builds, checks and compresses its own well; the parts are joined into one standard zip member (raw deflate blocks ended by a sync flush, combined CRC-32 |
| `fastscore.py` | 12-19: fast held-out scoring of stroke-frame variants: the curves go to the official score_well as arrays (rounded like the submission), no JSON round trip; wells are scored inside the workers. import fastscore as FS; FS.score(spec, ids=None) -> Series of per- |
| `fgo.sh` | bash fgo.sh <tag> '<extra spec json fields, e.g. "alt":{...}>' [K]  -> fast-scored variant, 9 processes |
| `filecmp.py` | two submission files against each other, well by well, without the strokes: curves (base paths only) of file A scored by the official metric with file B as "annotation" (whole image as zone); lists the wells that changed most. filecmp.py <zip a> <zip b> <out p |
| `finalcheck.py` | last check of a submission file: exactly the sample's ids, official parser, limits, raw and zip size, checksum. finalcheck.py <zip> |
| `finq.sh` |  |
| `firstrow.py` | first and last row covered by the kept curves of every well of a frame. firstrow.py <out> env as the frame (V.KM / windows) |
| `flips.py` | kept curve-windows whose 64-256 px joins add a large share of path: flips.py <val/test> -> fx/flips_<kind>.parquet (id, ya, k, score, len64, len256, jumps, single-row excursions, at edge) |
| `fplain.sh` | bash fplain.sh <tag> '<dec json>' '<extra fields or "x":0>'   stroke-free frame, fast scorer, summary against the old stroke-free file (max_jump 64) |
| `frag.py` | kept but failing curves that cover an annotated curve (recall >= 0.6): where does the annotated piece sit in the window, and what do the scores of the same curve next door say? |
| `frag.sh` |  |
| `frag0.py` | stroke-free geometry: curves whose annotated partner covers only part of them inside the window: where does the annotated piece sit, how long is it, what do the neighbouring windows say? |
| `frag0.sh` |  |
| `frame_strips.sh` | bash frame_strips.sh <tag> <rescored dump dir> <solution parquet>     kept-curve frame of one model -> pairs with the annotation -> strip table fx/strip_tab_<tag> |
| `fs_own.sh` |  |
| `fuse_new.sh` | old and new keep/drop scores of the same six members, fused and scored on the held-out wells at several thresholds |
| `fz8.sh` | six members with version B's scores, plus x09 and x06 as further tracers (weights 0 / 1 / 2 against 2), held-out wells |
| `fzd1.sh` |  |
| `fzdelta.sh` | fusion of the six production members on b12 with corrected keep scores.   fzdelta.sh <column> ... |
| `gaps.py` | blank rows (no ink over the whole width) of a scan: runs, their positions, cumulative count against the measured shift of the annotation. gaps.py |
| `grid/rowmode.py` | Row-centre and production-stroke hit rates of paired candidates by scan mode x row width (stroke-free j256 frame, b12), and the same restricted to rows that pass the production guards (>= 16 rows from the ends). |
| `grid/rowphase.py` | Row-centre hit rate (stroke-free j256 frame, paired candidates) by the well's annotation step class and row width; for 5-px-grid wells also by the row's offset from the annotation's vertex rows. |
| `grid/vgrid.py` | 12-19: structure of the annotation vertices: are the vertex y on a regular grid (step, phase)? x integer? per well and overall. Reads the raw train_curves_*.csv (id, curves, zone). |
| `grid/zoom.py` | Zoomed crop of a scan with the annotation polyline and its vertices. usage: zoom.py out.png wid y0 y1 x0 x1 [zoom] |
| `gridstart.py` | row where the vertical frame lines of the log body begin (0 = normal crop) and end; gridstart.py -> gridstart.parquet |
| `i02x.sh` | keep/drop scores of i02 with the unseen wells of x09 in the training (weight 0.4), then fusions of the six members with i02 at several weights (held-out wells, same member tables as production) |
| `inkall.py` | share of annotated points that lie on ink, for every labelled well (10 stripes of 1,024 rows), on steep pieces only + the same share for the annotation moved by 37 rows (chance level) |
| `inodes.py` | all files of the project with inode, size, link count -> fx/inodes.parquet ; printed: real size (every inode once) and bytes that exist only inside a folder |
| `inventory.sh` | sizes of my rogii folders (hard links counted once within one du call) |
| `join_lc.py` | learning curve of the long-join selector: out-of-fold value with a share of the training wells, 6 repeats |
| `join_sel.py` | selector of long joins: out-of-fold p(join is annotated) by well; first-order value of rules; p tables. join_sel.py <val table> <out> [test table] [test out] |
| `join_sel2.py` | selector of long joins: out-of-fold p(join is annotated) by well; first-order value of rules; p tables. join_sel.py <val table> <out> [test table] [test out] |
| `join_small.py` |  |
| `join_tab.py` | 12-19: every sideways jump > 64 px between consecutive rows of the kept curves when the decode joins all of them (max_jump 4000), current per-mode frame. join_tab.py <val/test> <out dir> <alt sidecar> <conf dir> [i/n] -> <out>/<wid>.npz: m (ya, k, part, seg, L |
| `join_tab2.py` | 12-19: every sideways jump > 64 px between consecutive rows of the kept curves when the decode joins all of them (max_jump 4000), current per-mode frame. join_tab.py <val/test> <out dir> <alt sidecar> <conf dir> [i/n] -> <out>/<wid>.npz: m (ya, k, part, seg, L |
| `join_tab3.py` | 12-19: every sideways jump > 64 px between consecutive rows of the kept curves when the decode joins all of them (max_jump 4000), current per-mode frame. join_tab.py <val/test> <out dir> <alt sidecar> <conf dir> [i/n] -> <out>/<wid>.npz: m (ya, k, part, seg, L |
| `join_tab9.py` | long sideways jumps (> 256 px between consecutive rows) of the kept curves on wells the tracing model never saw; like join_tab2.py but with the annotation partner matched here and without the inputs that need other models (src, src_any, q* = NaN). join_tab9.py |
| `join_x.py` | join selector: trained on b12 (production table) against trained on x09's unseen wells (5 folds by well), both scored on the unseen wells; first-order value in pt (full set of 1,499 wells = 100 %) |
| `joinlen.py` | path length per well with short joins only (64 px / 2 rows) and with the current rule (256 px / 8 rows) and the learned joins: joinlen.py <val/test> |
| `joinq.sh` |  |
| `jt9.sh` |  |
| `km_from_dump.py` | score table (id, ya, k, f) of a rescored dump folder: km_from_dump.py <dump dir> <out parquet> |
| `krun.sh` | krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent |
| `krun2.sh` | krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent |
| `krun3.sh` | krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent |
| `krun4.sh` | krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent |
| `krun5.sh` | krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent |
| `ledger.py` | per-window fate of every curve in the current frame (stroke-free geometry with joins + fill + strips is enough for matching): spurious and missed curves by type. ledger.py <i/n> |
| `lgbspeed.py` |  |
| `linkcheck.py` |  |
| `lobo.py` | first-pass settings, leave-one-batch-out on x09's four unseen batches (XGBoost on the CPU, wells weighted by 1 / sqrt(candidates)). lobo.py <name> '<xgb overrides>' <trees> <seeds> |
| `lobo.sh` |  |
| `lone.py` | value of ADDING each left-out candidate of a window (official matching on the candidate's own path), with the free space around it. lone.py <out> |
| `margin.py` | where kept curves lie relative to the x-edges of the annotated zone (edge at 0, positive = inside): fate by distance of the curve's median x to the nearest zone edge |
| `memtest.py` |  |
| `merge_agree.py` | 12-19 forensics: per-row member agreement of every fused cluster, written as the 'rowp' sidecar of a merged dump folder (uint8 = agreeing other members + 16 * present other members; 255 = single-member cluster), same layout as lo / hi. Clusters are rebuilt wit |
| `mergerule.py` | 12-19: merge rule for coincident curves (label-free). At every boundary between two consecutive dump windows, kept candidates that reach the bottom edge of the upper window ('enders') are matched one-to-one to kept candidates that start at the top edge of the  |
| `meta_all.py` | file-level and layout-level properties of every scan: TIFF tags, size, first / last row with ink, top margin, vertical grid period |
| `meta_all.sh` |  |
| `miss.py` | matched pairs of the present stroke-free path: where are the annotated points that stay farther than 4 px from it? miss.py '<spec>' |
| `miss_geo.py` | 12-19: geometry of the annotated points that a paired kept curve misses although it has the row and no source model covers them ("dev / nobody"): how far beyond the row interval, at a sideways extreme of the annotation (spike tip) or not, on ink or not, wide o |
| `misscat.py` | Where do the off-annotation rows of paired candidates lie? Share of the precision loss (stroke-free frame) by category. |
| `mkpool.py` | writes a GPU job for the pooled keep / drop step (fx/pool.py). mkpool.py <name> '<cfg overrides>' [test] -> runs/gbst/<name>.py, config fx/pools/<name>/cfg.json, log fx/pools/<name>.log |
| `nbscore.sh` | bash nbscore.sh <run folder name> <tag> <K> <THK> [split threshold] [keep threshold]   official held-out score (b12) of the frame and selectors that a notebook run produced |
| `nearF.py` | near misses in the CURRENT full frame with strokes: every kept but unmatched curve with its best unmatched annotated partner: P, R, F, rows covered. nearF.py '<spec json>' <out parquet> |
| `near_pairs.py` | 12-19: near pairs on b12 (stroke-free frame, j256): after the metric's own pairing (F >= 0.5), the unpaired kept curves and missed annotations of a window are matched again on F >= 0.02 -> fx/near.parquet (id, ya, k, gi, P, R, F, n_g, n_p, nwin) |
| `offs.py` | constant sideways (ox) and vertical (oy) offset between annotation and our matched curves, per held-out well; and the gain in row hits from removing it |
| `oracles.py` | 12-19 forensics: oracle ladder on the per-mode frame (b12): what would perfect duplication / de-duplication / near-pair repair give? For every window: full F / P / R matrices between kept predictions and annotations (stroke-free j256 frame), the metric's assig |
| `overlap.py` | paged scans: gap length and repeated strip at every page break (rows below the gap that repeat rows above it), labelled scans with their status and the test scans |
| `own9.sh` | keep/drop model of x09 trained on its own unseen wells (5-fold) against the one fitted on b12 (i02 table): official score of the 1,499 wells, stroke-free and with strokes |
| `padn.sh` |  |
| `padn9.sh` |  |
| `padq.sh` |  |
| `pagegap.py` | page structure of every scan: runs of rows without ink over the whole width (page gaps), their spacing; header remains at the top. pagegap.py -> pagegap.parquet (one row per scan) + pagegap_runs.pkl |
| `pagegap.sh` |  |
| `pagegap14.py` | page structure of every scan: runs of rows without ink over the whole width (page gaps), their spacing; header remains at the top. pagegap.py -> pagegap.parquet (one row per scan) + pagegap14_runs.pkl |
| `pairloss.py` | matched pairs of the full frame (with strokes): loss by density of the annotated curve (path length / height) and by F; P and R of each. pairloss.py '<spec>' <out> |
| `pairloss.sh` |  |
| `partstat.py` | annotated curves per window and annotated tracks by batch, for comparable scans (annotation only) |
| `peek_zero.py` |  |
| `pfold.sh` |  |
| `plainframe.sh` | plainframe.sh <tag> <s52 mval dir> <s24 mval dir> [tau]   held-out wells, stroke-free, only the fused keep decisions (per-mode frame, no fills / learned joins / edges) |
| `ploss.py` | where the precision loss of matched pairs sits in a variant: by stroke share (points / distinct points) and by precision level; sample of wells. ploss.py '<spec>' <i/n> |
| `poke_sep.py` | can the curves of unannotated tracks be recognised without labels? features of every kept curve from the fused dump (first-stage zone head etc.) |
| `pokes.py` | 12-20: kept curves of every scored window: share of their path inside the annotated zone, and their fate (paired / spurious / idle). pokes.py <i/n> |
| `pol/ev.py` | AUC / log loss (wells equal; at the test's type mix; by type) of the fold predictions and of averages in log-odds. ev.py g ge nfe g+nfe ... |
| `pol/lc.py` | learning curve of the pooled keep / drop model in the replay: how much do further unseen wells bring? lc.py <target x06/x09> <number of unseen wells> <seed> [ordinary first: 0/1] training: both siblings on b12 (0.5) + n wells drawn from the other sibling's uns |
| `pol/lc.sh` |  |
| `pol/net.py` |  |
| `pol/net2.py` |  |
| `pol/net3.py` |  |
| `pol/prep.py` | x09's 1,499 unseen wells as tokens (candidate = token): 98 features as normal scores + missing flags, query embedding, window / chain / well index, target, weight, fold -> pol/x09new.npz |
| `pol/trees.py` | tree model, 5 folds by well on x09's unseen wells. trees.py <g/ge> <fold> g = the 98 features, ge = + the embedding (64 main directions of the candidate, 32 of its chain's mean) |
| `pol/trees.sh` |  |
| `pol/xmis.py` | why are unseen wells of the same tracing model worth more than a sibling's? xmis.py <target> <variant> lobo : target's own unseen wells of the two OTHER batches (no same-batch wells) sib : as many wells (985) of the sibling; sibq = the target's features mapped |
| `pol/xmis.sh` |  |
| `pool.py` | One keep/drop model for all members: candidates of the members and of two further tracing models on the held-out wells (several views of the same well) and of the further models on wells they never saw. pool.py <cfg.json> fold <k> log-odds at every member's ca |
| `pool1.sh` |  |
| `pool_v1.py` | One keep/drop model for all members: candidates of the members and of two further tracing models on the held-out wells (several views of the same well) and of the further models on wells they never saw. pool.py <cfg.json> fold <k> log-odds at every member's ca |
| `poolb.sh` | version B of the pooled keep / drop model as soon as x06's candidate table is there: folds + all wells + test scores of the 11 members on GPU 2, then the third sibling model may start |
| `poolb2.sh` |  |
| `poolt2.sh` |  |
| `post96.sh` |  |
| `post96b.sh` | corrected build of s96, then store (atomic) and check it: official parser, sizes, and all 1,000 scans against version C |
| `postc.sh` | after the build of version C: store the file, independent check, full held-out score, comparison with the submitted file |
| `prep_val.sh` | 12-19 forensics: held-out (b12) side of the current best per-mode configuration (1-bit from s24, other modes from s52a_1). |
| `prodnew.py` | the six production keep/drop models (fitted on the 415 b12 wells) as an average, at x09's candidates of b09-b11 (1,474 wells nobody has seen), against models fitted on other batches. prodnew.py fit / score <column> |
| `prodnew.sh` |  |
| `rareq.sh` |  |
| `recall_miss.py` | 12-19: where the annotated points missed by a paired kept curve are, and who covers them (first order, plain pt of the final score). Coverage is tested against the row intervals (2 px rows, +-4 px): a = any matched source path (12), o = another kept candidate  |
| `rep41.py` |  |
| `rep41.sh` | rep41.sh <trim> <name suffix> '<json of strip extras>'   mean score of the 33 new (x09) and 8 old (fusion) repeated-track scans, stroke-free |
| `rep41b.sh` | rep41b.sh <name suffix> '<json merged into the spec>'   mean score of the 33 + 8 repeated-track scans (stroke-free), split at the copy borders, other spec fields free |
| `rep_pipe.sh` | single-copy predictions of x09 (tag fmask, dump of x09_s301) -> candidate table, keep scores (model fitted on b12), rescored dump, score table |
| `rep_score.py` | official scores of chosen wells under several frames: plain decode with joins <= 256 px, no strokes. rep_score.py <ids file> '<json {name: spec}>' env: SOL_PATH, G1_PRED, G1_TABLE, G1_COL, G1_FIX_PRED, G1_FIX_TABLE, RF_* |
| `repspec.py` |  |
| `rk_feat.py` | 12-19: row features for ranking stroke rows inside every kept curve (production per-mode frame). rk_feat.py <val/test> <out dir> <alt sidecar dir> '<json list of confidence dirs>' [shard i/n] Eligible rows as in dots_for (width > 3 px, >= 16 rows from the curv |
| `rk_feat_v1.py` | 12-19: row features for ranking stroke rows inside every kept curve (production per-mode frame). rk_feat.py <val/test> <out dir> <alt sidecar dir> '<json list of confidence dirs>' [shard i/n] Eligible rows as in dots_for (width > 3 px, >= 16 rows from the curv |
| `rk_lab.py` | 12-19: hit shares of strokes of three lengths on a fixed sample of eligible rows (<= 32 per paired curve): half-length a = clip(f x width, 1, cap) for (f, cap) = (0.25, 16), (0.35, 32), (0.45, 64); 11 points per stroke against the PAIRED annotation inside the  |
| `rk_lab2.py` | 12-19: hit shares of strokes of three lengths on a fixed sample of eligible rows (<= 32 per paired curve): half-length a = clip(f x width, 1, cap) for (f, cap) = (0.25, 16), (0.35, 32), (0.45, 64); 11 points per stroke against the PAIRED annotation inside the  |
| `rk_lc.py` | learning curve of the stroke ranker over wells: out-of-fold AUC and hit rate when only a share of the training wells is used. rk_lc.py <features> <labels> <option> |
| `rk_lc_0.sh` |  |
| `rk_lc_1.sh` |  |
| `rk_lc_2.sh` |  |
| `rk_pred.py` | all-well ranker applied to feature files: rk_pred.py <feature dir> <model dir of one option> <out dir> [i/n] |
| `rk_train.py` | 12-19: stroke-row ranker. LightGBM on the hit share of the production stroke, 5 folds by well; out-of-fold p for every eligible row. rk_train.py <feature dir> <out dir> [drop feature names, comma separated] [per-curve sample] -> <out>/<wid>.npz (ya, k, row, p) |
| `rk_train2.py` | 12-19: stroke-row ranker for ONE stroke length. rk_train2.py <feature dir> <label dir> <out dir> <option 0/1/2> [dropped features] [test feature dir] [test out dir] Labels: fixed sample of rk_lab.py (seeded by the well id). Out-of-fold p for every eligible hel |
| `rk_train3.py` | 12-20: rk_train2 + what the same curve does in the neighbouring windows (BRK = folder of brk/feat.py, BRK_T for the test). rk_train3.py <feature dir> <label dir> <out dir> <option 0/1/2> [dropped features] [test feature dir] [test out dir] Labels: fixed sample |
| `rowagg.py` | Aggregate the row diagnostic: hit rate of row centres / production strokes by row class, and a per-pair site table for the simulator. |
| `rowdiag.py` | 12-19 forensics: row-level reliability of every PAIRED kept candidate on b12 (per-mode configuration, j256 / gap 8 decode). For each pair (candidate <-> annotation, as the metric pairs the stroke-free frame): base points N / good, R, F, path length, and per pr |
| `rowper.py` | precise vertical period of the horizontal grid lines of a scan: row darkness profile over the whole height, spectrum peak refined. rowper.py <ids file/all:<parts>/test> <out> |
| `rows_of.py` |  |
| `run_s70.sh` |  |
| `run_s70b.sh` |  |
| `runpos.py` | Stroke-site reliability by position inside a run of consecutive wide rows (thick sideways ink): middle rows vs edge rows. |
| `s2b12.py` | target: x09's candidates on b12. Keep/drop models of the SAME tracing model with different training wells. s2b12.py <variant> -> fx/s2b12/<variant>.parquet (scores per candidate), <variant>_pw.parquet (official score per well) |
| `s2b12.sh` |  |
| `s2batch.py` | why does a keep/drop model fitted on x09's own unseen wells beat the one fitted on b12? target: x09's candidates on the wells of one part; training sets of controlled size and origin. s2batch.py <part> <variant> |
| `s2batch.sh` |  |
| `s2batch2.py` | why does a keep/drop model fitted on x09's own unseen wells beat the one fitted on b12? target: x09's candidates on the wells of one part; training sets of controlled size and origin. s2batch.py <part> <variant> |
| `s2big.py` | settings for the LARGE keep/drop model: x09's four unseen batches (b09-b12), each scored by a model of the other three (~1,400 wells). s2big.py <shard i/n> log loss / AUC with wells weighted equally, over all wells and at the test's mix of scan types; predicti |
| `s2big.sh` |  |
| `s2bigsc.py` | official stroke-free scores on b09-b11 of the saved leave-one-batch-out predictions (fx/s2big/<name>.parquet). s2bigsc.py <name> |
| `s2bigsc.sh` |  |
| `s2cmp.py` | per-well official scores of several score tables of one member (held-out wells), paired comparison. s2cmp.py <member> <table:tau> ... first = reference |
| `s2delta.py` | transfer of further unseen wells to the production keep/drop models without a model mismatch. A = model of x09's b12 candidates only, B = model of x09's candidates on b12 + b09-b11 (same features, same tracing model): the difference logit B - logit A, taken at |
| `s2delta.sh` |  |
| `s2dom.py` | keep/drop model of one adapted member with the unseen wells of x09 as further training data and a flag for the data source. s2dom.py <member> <variant name> <weight of the new wells> <flag 0/1> [trees] [leaves] |
| `s2dom.sh` |  |
| `s2hp.py` | settings of the keep/drop model judged where they matter: fitted on x09's b12 candidates (411 wells), scored on x09's candidates of b09-b11 (1,474 unseen wells). s2hp.py <shard i/n> prints log loss and AUC with wells weighted equally, also re-weighted to the t |
| `s2hp.sh` |  |
| `s2hps.py` | official stroke-free scores on b09-b11 (1,474 unseen wells) of the probabilities saved by s2hp.py. s2hps.py <name> [<thresholds>] -> fx/s2parts/hp_<name>.parquet |
| `s2hps.sh` |  |
| `s2new.sh` | bash s2new.sh <output table name> <extra dirs, comma-separated>    out-of-fold keep/drop scores of the six adapted members with further unseen wells in the training |
| `s2new_1.sh` |  |
| `s2parts.py` | keep/drop models of x09 (same tracing model everywhere, no mismatch): target batch scored with a model fitted on the wells of given other batches. s2parts.py <target part> <training parts, comma-separated> <name> -> fx/s2parts/<name>_<target>.parquet: official |
| `s2parts.sh` |  |
| `s2pool.py` | pooled keep/drop model for the production members: candidates of several tracing models, b12 wells (several views of the same well) + wells of other batches that x09 / x06 never saw; misplaced wells left out. s2pool.py val <name> <fold> '<cfg json>' -> fx/s2po |
| `s2pool.sh` | s2pool.sh <name> '<cfg>' : five folds (two at a time), join, fusion of the six members on b12 at 75 and 100 % |
| `s84env.sh` | source this: environment and spec ($X/spec84.json) of the s84 method on the 415 held-out wells |
| `safe9.sh` | stroke-free file: edges left out (plain cut) with the old and the new selector, official score on the 1,499 unseen wells |
| `safeq.sh` |  |
| `scalefit.py` | annotation vs our curves under a vertical scale: normalised cross-correlation of the curve signals x(y) (free horizontal scale / offset), grid of scales. scalefit.py <ids file> <out> [pred frame env] |
| `second.sh` | second.sh <pool name> <fits at once>   second pass in parallel parts (first pass = folds + all must be there) |
| `second_t2.sh` |  |
| `secq.sh` |  |
| `selfcmp.py` | how strongly does each step change each well? consecutive variants scored against each other with the official metric over the whole image (earlier variant = "annotation"): selfcmp.py <val/test> '<json list of specs>' <out parquet> [i/n] |
| `selfcmp.sh` |  |
| `selfdiff.py` | two submission files: for a sample of wells, mean score of B when A is taken as the annotation (whole tracks as zone) -> how much really changed. selfdiff.py <zip A> <zip B> <n> |
| `shift.py` | test against held-out: inputs and outputs of the stroke rankers, selectors and joins (flagged repeated-track wells left out of both). |
| `shiftcorr.py` | annotations that do not lie on ink: best 2-D shift (any size) between the annotation and OUR curves (kept candidates), by FFT cross-correlation of coarse rasters. shiftcorr.py <ids file> <out> |
| `shiftloc.py` | local vertical / horizontal shift of the annotation against our curves, chunk by chunk of the annotation. shiftloc.py <ids file> <out> [chunk] [max shift] |
| `short.py` | kept curves by the length they have inside the zone of a window: share matched and value of keeping them; and annotated curves by their length: share found (stroke-free frame) |
| `sim.py` | Offline simulator of stroke allocation on the row diagnostic (pairs fixed as in the stroke-free frame). P' = (good + sum of stroke hits) / (N + sum of stroke points); F' = 2 P' R / (P' + R); window S changes by sum(dF) / ((n_g + n_p) / 2). Policies choose the  |
| `simcheck.py` |  |
| `sl/cand.py` | nearly straight candidates (residual <= RES px over >= 300 px) of every window with image features; held-out: target and value. cand.py <val/test> <out> [i/n] |
| `sl/color.py` | ink colour under straight annotated curve-windows (res <= 8 px), missed and found |
| `sl/learn.py` | keep decision for nearly straight candidates re-learned with image features; out of fold by well; value relative to the present rule (score >= .35) |
| `sl/learn_all.py` | keep decision for nearly candidates re-learned with image features; out of fold by well; value relative to the present rule (score >= .35) |
| `sl/straight.py` | annotated curve-windows by straightness: matched, dropped, no candidate (current frame, held-out) |
| `stack.py` | second pass of the keep / drop decision: inputs = first-pass score of the candidate, of the same curve in the other windows of the well (chain ch) and of its window / track; leave-one-batch-out on x09's four unseen batches. stack.py -> log loss / AUC before an |
| `stacksc.sh` |  |
| `start_rep.sh` |  |
| `stoptree.sh` | stoptree.sh <pid of my wrapper>  : stops that process and all its descendants (only processes of this user), prints what was stopped |
| `strip_rule.py` | training-free value of leaving a strip out: gain = P(own curve not annotated and neighbour track annotated) * 0.5 S - P(own annotated) * 0.5 * share of path lost |
| `strip_sel.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel2.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel3.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel4.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel5.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel6.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel7.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_sel8.py` | selector of track-edge strips to leave out (out-of-fold by well). strip_sel.py <val table> <out> [test table] [test out] |
| `strip_tab.py` | 12-20: track-edge strips. For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting ( |
| `strip_tab2.py` | 12-20: track-edge strips. For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting ( |
| `strip_tab3.py` | 12-20: track-edge strips. For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting ( |
| `strip_tab4.py` | 12-20: track-edge strips. For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting ( |
| `strip_tab5.py` | 12-20: track-edge strips. For every kept curve and side: the part of its path within DEL px of its own x-extreme, features, and on held-out wells the true first-order effect (plain pt) of leaving that strip out: a curve of an unannotated track stops counting ( |
| `tabeq.py` | are the candidate tables that the pooled model was trained on identical to those the package computes itself (run final_s92, bit-identical rebuild of s84)? |
| `tauq.sh` |  |
| `test_rk.sh` | test side of the ranker for a set of confidence sources:  bash test_rk.sh <feature dir name> <model dir name> <pred dir name> <member> [<member> ...] |
| `testdiff.py` | new against submitted keep decisions on the test scans (fused tables with geometry): curves kept per window and well, by scan type; the wells with the largest changes. testdiff.py <new s52 mtest dir> <new s24 mtest dir> [out parquet] |
| `th_feat.py` | 12-19: row features for ranking stroke rows inside every kept curve (production per-mode frame). rk_feat.py <val/test> <out dir> <alt sidecar dir> '<json list of confidence dirs>' [shard i/n] Eligible rows as in dots_for (width > 3 px, >= 16 rows from the curv |
| `th_train.py` | ranker of thin rows on curves without sideways rows: out-of-fold p per row (5 folds by well), model of all wells, test predictions. th_train.py <val features> <out> [<test features> <test out>] |
| `tidy20.py` | tidy-up of 12-20 on request: plan -> review -> delete, every entry logged with size, reason and the way to get it back. tidy20.py plan / run |
| `tidy21.py` | second tidy-up of 12-20 (after the last submission) on request: plan -> review -> delete, every entry logged in progress/deleted_1220.tsv. tidy21.py plan1 / run1 / plan2 / run2 1 = redundant now; 2 = intermediate results of the final file, only after its score |
| `tidy21.sh` |  |
| `tiff/census.py` | 12-19: census of the raw TIFF structure of every scan (train + test): pages / IFDs, shapes, and all header tags. |
| `tipq.sh` |  |
| `tips.py` | swing tips of matched kept curves: how far does the annotation reach beyond (or stay short of) our tip? b12, production frame |
| `topq.sh` |  |
| `trackfill.py` | 12-19: 'empty x-range fill'. A dropped candidate whose x-extent overlaps no kept candidate is either in an unannotated track (outside the zone: ignored by the metric) or the curve of an annotated track we left empty (a gain if it pairs). Emit the best dropped  |
| `twins.py` | For the dup-oracle cases (a missed annotation covered by an already paired prediction): is there a dropped TWIN candidate (any fused score) running with the paired candidate, and what is its score? Also: twins among kept candidates (dedup side). |
| `typethr.py` | keep threshold by scan type on the 2,957 unseen wells (75 / 25 blend of the replay), paired against 0.35 |
| `uni.py` | rows of a scan that are uniform (all pixels equal / nearly equal): cumulative count against the measured shift of the annotation |
| `viz96.sh` |  |
| `viz_cen.py` | contact sheet of the worst wells of a labelled frame: scan / our kept curves (green matched, red spurious) / annotation (blue matched, orange missed); window with the median score among the losing ones viz_cen.py <out png> <cols> <rows per tile> <wid> ... (fra |
| `viz_comb.py` | pieces of the submitted curves near a track edge, every piece in its own colour: viz_comb.py <zip> <out> <scale> <wid:y0:rows:x0:x1> ... |
| `viz_dep.py` | scan and the in-zone part (red) of spurious curves whose body (gray-blue) lies outside the annotated zone (green tint = zone): viz_dep.py <out> <spec> <wid:ya> ... |
| `viz_dip.py` | windows with kept curves that only dip into the annotated zone: viz_dip.py <out> <wid:ya:y0:rows> ... zone = green band edges, dipping curves red, correct curves blue, idle grey |
| `viz_dup.py` |  |
| `viz_gap.py` |  |
| `viz_join.py` | draw the curves of a test well without strokes, with the accepted joins in red: viz_join.py <out png> <wid:ya[:rows]> ... (env as the test build) |
| `viz_led.py` | scan / our kept curves (green = matched, red = spurious) / annotation (blue = matched, orange = missed): viz_led.py <out> <wid:ya:y0:rows> ... |
| `viz_low.py` | contact sheet: scan next to our submitted curves: viz_low.py <zip> <out> <cols> <wid:y0:rows> ... |
| `viz_pair.py` | held-out windows with poorly matched pairs: scan / our path (green where on the paired annotation, red where not) / annotation (blue). viz_pair.py <out> <wid:ya:y0:rows> ... |
| `viz_raw.py` | plain scan crops at three heights: viz_raw.py <out> <cols> <rows> <wid> ... |
| `viz_rep.py` | repeated-track scans under a spec: scan / our curves as submitted (green matched, red counted and unmatched, grey ignored) / annotation: viz_rep.py <out> <cols> <rows> '<spec>' <wid> ... |
| `viz_strip.py` | test windows with cut strips: viz_strip.py <out> <wid:ya:y0:rows> ... kept path blue, cut part red |
| `viz_sub.py` | draws the curves of finished submission files on the test scans (every curve another colour, strokes included): scan / file A / file B. viz_sub.py <out png> <rows> <zip A> <zip B> <wid[:y0]> ... |
| `viz_td.py` | scan / submitted kept curves / new kept curves (added: blue, dropped: red in the middle picture) for test scans, window with the largest change. viz_td.py <out png> <rows> <new s52 dir> <new s24 dir> <wid> ... |
| `viz_test.py` | test wells under a build spec: scan / our curves (one colour per curve): viz_test.py <out> <cols> <rows per tile> '<spec>' <wid[:row]> ... env as build_sh.sh |
| `viz_top.py` |  |
| `viz_tops.py` |  |
| `viz_win.py` | given windows: scan / ours (green matched, red spurious, grey outside the zone) / annotation (blue matched, orange missed), zone tinted: viz_win.py <out> <cols> <wid:ya:y0:rows> ... |
| `viztest.sh` | viztest.sh <png> <cols> <rows> ids...   our stroke-free curves of the present test frame |
| `wcheck.py` | are the model weights of the run folders contained in the package (artifacts_s92/models)? wcheck.py <i> <n> |
| `where.py` | loss ledger of a variant on held-out (official matching): pairs, missed, spurious, mean F / P / R of pairs. where.py '<json list of specs>' |
| `wraps.py` | how annotators treat wrap-arounds: per labelled well and curve the sideways jumps > 200 px within 8 rows that are DRAWN (a segment of one piece) and those left OPEN (end of a piece -> start of another piece of the same curve, or of another curve) |
| `x03_short.sh` | x03's predictions of the 568 test-like wells (and the ordinary ones that are there) -> candidate table -> replay test and pooled model of version C |
| `x06_chain.sh` | 12-20: waits for the dumps of x06_s302 on its 1,500 unseen wells -> merge, candidate table, keep/drop scores (model of the same recipe, fitted on b12) -> kept-curve frame -> |
| `x06_short.sh` |  |
| `x06val.sh` | x06 on b12 -> candidate table (the same steps as for x09) |
| `x09_chain.sh` | 12-20: waits for the dumps of x09_s301 on its 1,499 unseen wells -> merge, candidate table, keep/drop scores (model of the same recipe, fitted on b12) -> kept-curve frame -> |
| `x09_early.sh` | early look: the wells x09_s301 has already dumped -> merge, table, keep scores, rescored dump, score table, census    bash x09_early.sh <tag> |
| `x09_eval.py` | 12-20: edge-strip selector on wells no model part has seen. tables strip_tab_x09 (new wells, single model) and strip_tab5v (b12, fusion); values in points of a 415-well set (x09 rescaled); a wrong flag costs NEGW x the loss of leaving the strip out (split trea |
| `x09_evals.sh` | the evaluations of x09_eval.py, five at a time (4 threads each) |
| `x09dec.sh` | x09dec.sh <tag> '<json of spec overrides>' <K>   official score of the x09 frame (1,499 unseen wells) with other decode / stroke settings (no split edges) |
| `x09dec2.sh` | x09dec2.sh <tag> '<json of spec overrides>' <K>   official score of x09's 1,499 unseen wells, keep scores of its own cross-validated model (fs/x09_own) |
| `x09decq.sh` | queue of decode settings on the 1,499 unseen wells, three at a time |
| `x09split.sh` | x09split.sh <tag> <'' / strip dir> <thr>   official score of the x09 frame (1,499 unseen wells, stroke-free) with split edges |
| `x09val.sh` | 12-20 10:06: x09 on b12 -> candidate table; keep/drop model fitted on x09's own b12 candidates (415 wells, no sibling mismatch), scored on b09-b11 against fits on ~980 other wells of the same model |
| `x9k.sh` |  |
| `x9kp.sh` |  |
| `xfit.py` | exact vertical (and horizontal) map annotation -> image for the mis-scaled wells, from the matched templates refined to 1 px |
| `zerowin.py` | 12-19: the windows that score < 0.5 (b12, per-mode K3.5 frame). For each such window: would a vertical displacement of the annotation against our kept curves repair it? Search dy in [-400, 400] (step 2) and dx in [-12, 12] for the shift that maximises the wind |
| `zoom_pair.py` | zoom on one partly annotated curve: scan (x6) / same with the annotated rows marked at the left edge (blue) and our path's rows without annotation (red). zoom_pair.py <out> <wid:ya> ... |
| `zsel.sh` | edge selector trained on b12 + the 1,499 unseen wells, their candidates scored by x09's own keep/drop model (strip_tab_x09own), misplaced wells left out |

## `research/experiments/first_days` (35 scripts)

| Script | What it does |
|---|---|
| `bench_loader.py` |  |
| `cover_by_floor.py` | How many annotated curve-windows are reachable (a candidate with F >= 0.5) as a function of the class-score floor, by template familiarity. c01_r3 held-out dump (candidates down to 0.002). |
| `ctxtest_run.py` |  |
| `embtest2_run.py` |  |
| `embtest3_run.py` |  |
| `embtest_run.py` |  |
| `fz3.sh` | the two members of route 2 fused AFTER their own second stages (instead of one second stage on the raw-score merge) |
| `fz_rep.sh` |  |
| `geo_diag.py` | Why is F < 1 on matched pairs? For every matched pair: split the unmatched predicted length and the unmatched annotated length by cause. pred points with no annotated point within 4 px: rows where the annotated curve is absent (gap / curve ended / other sectio |
| `geo_var.sh` |  |
| `gt_bundle_color.py` | Are the strands of an annotated bundle told apart by ink colour? For annotated bundle pairs (windows with >= 6 curves): mean ink colour under each strand in rows where the two are > 6 px apart; colour distance between the two strands against the colour spread  |
| `gt_order.py` | Do the annotated strands of a bundle keep their left-to-right order along depth? Per pair of annotated curves that travel together in a window (within 4 px of each other in >= 30 % of their common rows, >= 200 common rows): share of the rows where they are cle |
| `lc.sh` |  |
| `leak.py` | How many spurious emitted curves are leaks from a neighbouring track into the padded edge of the zone? For every emitted candidate that matches no annotated curve: share of its predicted length that lies inside the zone. |
| `lib_data_before_color.py` | Training / validation data: crops of the scans with every annotated curve as per-row intervals. A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows: img uint8 (H, W, 3) white padded lohi float32 (K, H, 2) per- |
| `lib_data_before_ribbon.py` | Training / validation data: crops of the scans with every annotated curve as per-row intervals. A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows: img uint8 (H, W, 3) white padded lohi float32 (K, H, 2) per- |
| `lib_train_before_color.py` | Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so: * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA); * all logging goes to files in the run d |
| `lib_train_before_ribbon.py` | Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so: * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA); * all logging goes to files in the run d |
| `mp_smoke.py` |  |
| `oracle_group.py` |  |
| `oracle_sections.py` | Oracle: what if every predicted curve were cut along the annotated depth sections (zone rectangles)? For each kept candidate and each zone rectangle that contains it horizontally: emit the candidate's rows inside the rectangle's depth range as its own curve. U |
| `overfit_cpu.py` |  |
| `overfit_pred.py` |  |
| `recolor_probe.py` |  |
| `rib_debug.py` |  |
| `rib_viz.py` |  |
| `seams.py` |  |
| `swap_sep.py` | Where do identity swaps happen? For predicted points that lie on ANOTHER annotated curve (> 4 px from their own, <= 4 px from another): how far is the pair's own annotated curve from that other curve in the same row? If the two annotated strands are far apart  |
| `swap_share.py` | How much of the pair-level path deviation is identity swapping inside bundles? For every matched pair: predicted points that are > 4 px from their own annotated curve but <= 4 px from ANOTHER annotated curve of the window (and the mirror image for annotated po |
| `test_seams.py` |  |
| `test_stitch.py` |  |
| `uncovered.py` | Which annotated curves get no usable candidate (best F < 0.5 over ALL candidates with prob >= 0.05)? |
| `viz_bundle.py` |  |
| `width_insample.py` |  |
| `zoomtest_run.py` |  |

## `research/experiments/fusion_and_selftraining` (61 scripts)

| Script | What it does |
|---|---|
| `auto_eval.sh` | CPU, starts by itself when the held-out dumps of the new pair exist: like-for-like single-model pipelines, the swapped |
| `chain_gen2.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `chain_gen3.sh` | GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps |
| `chain_gen4.sh` | Next generation on one GPU, starts when the previous queue has finished: |
| `chain_main.sh` | GPU 1, main lineage: (c10_long is training) -> c12_long = c10_long + 24,000 supervised steps, started the moment c10 ends |
| `chain_side.sh` | GPU 2, side branch + service for the main lineage: |
| `dec_sweep_d10.sh` | held-out: is the decoder still at its optimum for the long self-training model? (official metric, d10 single pipeline) |
| `ev_lfo.sh` |  |
| `ev_tau.sh` |  |
| `fam_prior.py` | Family prior from the ANNOTATIONS of the training wells (no model involved): per (width, mode) family, along x: ctr = mean number of annotated curves per well centred there (smoothed), cov = share of wells with an annotated curve passing there, zone = share of |
| `fill_table.py` | Risk-free fill: in every window in which no candidate reaches tau, the top candidate (score >= floor) is lifted to tau + 0.01. An empty window scores 0 if it is scored at all, so an extra curve there cannot lower the window score. python fill_table.py <in_tabl |
| `final_val.sh` | held-out fusions among the long self-training models (run when both single pipelines have their held-out tables) |
| `final_val5.sh` | held-out guard for the five-model fusion (runs when both new single pipelines have their held-out tables) |
| `final_val6.sh` | held-out guard for today's last two submissions: the five members of submission 14 plus the hard-well model g31 |
| `fuse4_val.sh` | held-out: late fusion of submission 9's pipeline (geometry) with the single pipelines of c05_st and c04_st and the new pair (c10_long, c11_st) |
| `fuse6_val.sh` | held-out: late fusion of six lineage pipelines (submission 9's geometry first): do singles of pair members add, where does it saturate |
| `fuse_final.sh` | CPU: late fusion of pipelines -> held-out check of ONE fixed rule (plus the first member alone) -> fused test table -> submission file. |
| `fuse_twins.sh` | held-out: late fusion of submission 9's pipeline with the single-model pipelines of the two self-trained twins |
| `fuse_val_many.sh` | CPU, held-out only: one merge of many rescored pipelines, several fixed weightings. |
| `geo_mean_val.sh` | held-out: the six-member fusion with row-wise consensus geometry instead of the first member's geometry |
| `geo_rep_val.sh` | held-out: the six-member fusion with the geometry of a different first member / of the most confident member |
| `gq.bak_0230.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `gq.bak_0925.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `gq.bak_1625.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `gq.sh` | GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN |
| `mk_pseudo.sh` | pseudo-annotations for the next self-training step, from the production pipeline (held-out wells: out-of-fold scores; test: final model) |
| `mk_pseudo2.sh` | pseudo-annotations for the NEXT self-training step, from the new pair's pipeline (held-out: out-of-fold scores; test: final model) |
| `mk_pseudo3.sh` | pseudo-annotations from the d10_cst single pipeline (held-out: out-of-fold scores; test: final model) |
| `mk_pseudo4.sh` | pseudo-annotations from the fused pipeline of submission 11 (held-out: fusion of out-of-fold scores; test: final models) |
| `more_members_val.sh` | held-out side of extra fusion members that need no GPU: c03_long as a single pipeline and two cross pairs |
| `more_members_val2.sh` | held-out side of three more candidate members (single pipelines of the scale / rendering / piloted fine-tunes of c03_long) |
| `pairs_d10_val.sh` |  |
| `pipe_gen.sh` | CPU: two first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV + final fit) -> test scores |
| `pipe_genN.sh` | CPU: N first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV [+ final fit, test scores, file]). |
| `route.py` | Family-routed keep/drop scores for the test wells: a well whose (width, mode) family has NO held-out well (the second stage never saw the family) but >= MIN_X wells among the extra training wells takes its scores from the model fitted on held-out + extra wells |
| `route_batch1.sh` |  |
| `route_member.sh` | CPU: family-routed keep/drop scores for one pipeline's test table.   env: PN (name under runs/merged and subs) |
| `route_prod.sh` | CPU: family-routed keep/drop scores for the production pipeline's test table (submission 9's models) |
| `run_B.sh` |  |
| `run_C.sh` |  |
| `run_D.sh` |  |
| `run_E.sh` |  |
| `run_FG.sh` |  |
| `run_fp.sh` |  |
| `run_join.sh` |  |
| `run_lfo.sh` |  |
| `run_lfod.sh` |  |
| `run_lfox.sh` |  |
| `run_pairs.sh` |  |
| `run_single2.sh` |  |
| `run_single3.sh` |  |
| `run_singles.sh` |  |
| `run_thr.sh` |  |
| `run_wrap.sh` |  |
| `s2_feats.py` | Extra inputs for the keep/drop stage (computable for any dump, no labels): where a window lies inside the range in which the well / the candidate's chain shows curves, and the importance of a well's (mode x familiarity) cell in the test set. |
| `s2_fp.py` | Keep/drop stage with a FAMILY PRIOR built from the annotations of the training wells of the same (width, mode) family. Well-grouped CV (family present among the stage's own training wells) and leave-family-out. bash cpu.sh 8 s2_fp.py <val_pred_dir> <out.parque |
| `s2_lab.py` | Keep/drop-stage variants on the production candidate table, all out-of-fold by well (same 5 folds as production). Writes one score column per variant; the official metric is run on the columns afterwards (tools/dec_eval.py). bash cpu.sh 8 s2_lab.py <val_pred_d |
| `s2_lab2.py` | Second pass of the keep/drop stage (out-of-fold stacking by well) and the risk-free 'fill empty windows' rule. bash cpu.sh 8 s2_lab2.py <val_pred_dir> <lab1.parquet (column base)> <out.parquet> |
| `s2_lfo.py` | Keep/drop stage under LEAVE-FAMILY-OUT validation. 245 test wells (24.5 %) belong to (width, mode) families that have no well among the 415 held-out wells the second stage is fitted on; the usual CV (grouped by well) never tests that. Folds here hold out whole |
| `s2_lfod.py` | Leave-family-out check of the second stage on one pipeline's held-out table, with / without the extra training-well rows (the evidence behind family routing, repeated for a new first-stage model). bash cpu.sh 8 s2_lfod.py <val_pred_dir> <out.parquet> |
| `s2_lfox.py` | Does adding candidates of TRAINING wells (all 1-bit / palette training wells + 520 others, dumps of 12-04) to the second stage's training set repair the unseen-family penalty? Leave-family-out on b12 with / without the extra rows, and the ordinary well-grouped |

## `research/experiments/gpu_queue_1211` (3 scripts)

| Script | What it does |
|---|---|
| `plan_bp.sh` | after plan_swap (hf_sth before hf_stm): insert the 1-bit / palette specialist arm hf_bp right after hf_sth's dump on GPU 4 |
| `plan_fix.sh` | after the yardstick driver appends the arms to GPU 4's plan: hf_stm runs on GPU 3 instead -> neutralise its two lines on GPU 4 |
| `plan_swap.sh` | after the yardstick driver appends the arms to GPU 4's plan: run hf_sth (hard wells: validates the production recipe) before hf_stm (control) |

## `research/experiments/gpu_queue_final_days` (32 scripts)

| Script | What it does |
|---|---|
| `after_fusion.sh` | 12-19: once the plain-weight fusions with i02 are scored, score the cross-family rules on the same merge and print paired summaries. |
| `after_i02.sh` | 12-19: after the independent model i02_s201 finishes: dumps (held-out + test, side by side on GPU 2) -> single pipeline -> |
| `build_test_i02.sh` | 12-19: test file for a fusion that includes the independent member(s). |
| `build_test_mf.sh` | 12-19: test file for any fusion described by a member file. |
| `ctl.sh` | 12-19 control for the independent-member test: add lineage SIBLINGS (x chain) to the six-member fusion at the same weights. |
| `driver2.sh` | 12-19: keeps GPU 2 busy until 12-20 16:30 UTC. Sequence after i03_s202 (started by next_i03.sh): |
| `go_s96.sh` |  |
| `gpu_b12.sh` | 12-20: after the training of x06: x09 on b12 (is b12 special for the keep/drop models?), then x06 on the wells it never saw and on b12, then the training check of the package, then i03 as filler |
| `gpu_fam.sh` | 12-20: second model family (i02, x09, x06): after the training of x06: predictions of x09 and x06 on b12 and on the test, then x06 on the wells it never saw, then the training check of the package, then i03 as filler |
| `gpu_tail.sh` | 12-19 23:40: GPU 2 until 16:30 UTC 12-20: single-copy run of d10t WITH row confidences (31 repeated-track wells) -> resume i03_s202 (26.5k steps left) -> |
| `gpu_x03.sh` | 12-20 11:12: third sibling model (recipe of x06 / x09) without 900 test-like wells of b01-b05 -> predictions of those wells: further unseen wells for the pooled keep / drop model; the package check runs beside the start |
| `gpu_x03d.sh` | after the training of x03_s303: predictions of the 568 test-like wells it never saw (bw, pal, gray, rare layouts) first, in two streams; then the 332 ordinary ones; then the GPU check of the package |
| `gpu_x06.sh` | 12-20: after the training of x06_s302 (never saw b06-b08; started by gpu_x09.sh through NEXT_AFTER_X09): its dumps of those wells, then i03 resumes so that the card stays busy until 16:30 UTC |
| `gpu_x06b.sh` | 12-20: after the training of x06_s302 (never saw b06-b08; started by gpu_x09.sh through NEXT_AFTER_X09): its dumps of those wells, then i03 resumes so that the card stays busy until 16:30 UTC |
| `gpu_x09.sh` | 12-20 00:25: GPU 2 plan: i03 paused -> x09_s301 (never saw b09-b11, 16k steps) -> its dumps of those 1,499 wells (two halves side by side) -> i03 resumed -> STOP at 16:30 UTC |
| `grab.sh` | 12-19: wait for GPU 2 to be released by its current job, then start my GPU host process and the i02_s201 training at once. |
| `member_chain.sh` | dumps + single pipeline of one independent member:  bash member_chain.sh <run> <pipeline name> [checkpoint] |
| `mfuse.sh` | 12-19: held-out fusion of a base family with any number of independent members, scored in the production stroke frame. |
| `next_i03.sh` | 12-19: keep GPU 2 busy: when both dumps of i02_s201 are done, start the second independent member (i03_s202: same recipe, |
| `paired.py` | Paired held-out comparison of variant tags against a reference tag (per-well scores from g1/res): paired.py <ref tag> <tag> [<tag> ...] -> mean difference in points with SE, plain and test-mode reweighted, by mode and familiarity, wells better / worse, and the |
| `rowp_queue.sh` | 12-19 21:25: per-row confidences (dump_emb -> rowp/, dump_thr -> thr/) of the six production members, held-out + test side by side per member; |
| `submit_at.sh` | 12-20 00:00:20 UTC: submit the file named in NEXT_SUB (first line: zip, second line: description); edit NEXT_SUB to swap the file, delete it to cancel. |
| `submit_fallback.sh` | fallback, 12-20 16:20 UTC: submit the file named in NEXT_SUB (first line: zip, second line: description); edit NEXT_SUB to swap the file, delete it to cancel. |
| `submit_one.sh` | submit one file and wait for its public score:  bash submit_one.sh <zip> "<description>" |
| `submit_s84.sh` |  |
| `usage.sh` | 12-19: live usage log of GPU 2 (one line per minute) with an idle alarm; runs until 12-20 16:40 UTC. |
| `verify_prod.sh` | 12-19: rebuild the production test file with the current (patched) builders, all opt-in switches off, and compare md5 with the |
| `watch.sh` | events for the session monitor: GPU idle alarms, training errors, queue lines, verification-run failures, a status line every 15 minutes |
| `watch2.sh` | events for the session monitor: GPU idle alarms, training errors, queue lines, verification-run failures, a status line every 15 minutes |
| `wide.sh` | 12-19: wider lineage fusions on held-out wells (robustness question: does more averaging cost anything?) |
| `xfuse.py` | 12-19: cross-family fusion rules for a merged dump whose LAST member(s) are independent models. xfuse.py <merged_dir> <n_lineage> -> <merged_dir>/xfused.parquet with one score column per rule (id, ya, k, <rule>...) L = production score of the lineage members ( |
| `xfuse_eval.sh` | stroke-frame held-out scores of the cross-family rules on a merged held-out dir:  bash xfuse_eval.sh <fusion name> <n lineage> <lineage weights> "<rule columns>" |

## `research/experiments/loss_decomposition` (10 scripts)

| Script | What it does |
|---|---|
| `chop.py` | How common is the 'chopped' annotation style: one visual curve annotated as consecutive separate objects (object B starts where object A ends, at nearly the same x)? All training wells; per well: number of continuation joints, their spacing. |
| `dup_img.py` | Unbiased estimate of annotator agreement: find training scans that are the SAME IMAGE (same width, mode, height within 3 rows, pixel content equal in sampled bands) without looking at the annotation, then score one annotation against the other with the officia |
| `emb_test.py` | Is there unused keep/drop information in the first stage's query embeddings? Held-out wells only (the first stage never saw them), nested cross-validation by well so that nothing leaks: outer 5 folds: second stage (LightGBM, production size) with / without an  |
| `join_oracle.py` | At a persistent jump of a kept candidate (>= 150 px between consecutive rows): does the annotation contain a JOIN (a near- horizontal stretch covering the jump span at that row)? Oracle: add the join to the candidate at exactly those events. Also 'join all per |
| `shiftcopy.py` | Are there annotated stretches that are a SIDEWAYS-SHIFTED COPY of a traced curve (annotation at the unwrapped position of a wrapped curve)? For every held-out well / window / annotated curve: rows where no candidate lies within 4 px; for those rows, look for a |
| `unwrap_oracle.py` | ORACLE: what is it worth to know where the annotation is a sideways-shifted copy of a traced curve? Variants (official metric, b12, production candidates and decisions, new decoder): base : production add : every detected stretch is ADDED as a new curve at the |
| `unwrap_oracle2.py` | ORACLE: what is it worth to know where the annotation is a sideways-shifted copy of a traced curve? Variants (official metric, b12, production candidates and decisions, new decoder): base : production add : every detected stretch is ADDED as a new curve at the |
| `win_decomp.py` | Per-window loss decomposition of the current pipeline on b12: where is the loss, by number of annotated curves in the window and by error type (missed / spurious / geometry). |
| `wrap_events.py` | What does the annotation do where a traced curve WRAPS (jumps by >= 150 px between consecutive rows)? For every kept candidate of the held-out wells: jump events; the annotated curve it follows on one side of the jump is looked up on the other side: A = annota |
| `zone_retr.py` | Evidence step for 'template retrieval': is the zone (which tracks the annotator worked in) of a held-out well better predicted by the annotated zones of the training wells with the same width and mode than by the model's own zone head? |

## `research/experiments/missing_candidates` (3 scripts)

| Script | What it does |
|---|---|
| `align.py` | Is an annotation that does not sit on ink a displaced copy of a curve that is on the scan? For chunks of 1600 rows of every annotated curve: ink agreement (share of curve points with ink within +-1 px) over a grid of shifts (dy, dx). |
| `align_all.py` | Displacement of the annotation relative to the ink, per well: 6 chunks of 1600 rows along the two most informative curves; best (dy, dx) in +-600 x +-80 px. Output: one row per (well, curve, chunk). |
| `nocand.py` | Why does an annotated curve-window have no candidate (F >= 0.5)? Reference merged dump, b12, by scan type. For every annotated curve-window: best F / precision / recall over all candidates (floor 0.05), share of its points within 4 px of ANY candidate, share o |

## `research/experiments/package_builders` (58 scripts)

| Script | What it does |
|---|---|
| `agree_test.sh` |  |
| `cmp_dumps.py` | Compares two dump folders array by array (tooling only). python cmp_dumps.py <dir_a> <dir_b> |
| `cmp_tables.py` | Compares a re-run pipeline's tables with the original ones (tooling only). python cmp_tables.py <run_work_dir> <pipeline name> [...] |
| `drypar.py` |  |
| `export_models.py` |  |
| `launch_bo_s96.sh` |  |
| `launch_build_s96.sh` |  |
| `launch_final_s75.sh` |  |
| `launch_final_s90.sh` |  |
| `launch_final_s91_try.sh` |  |
| `launch_final_s92.sh` |  |
| `launch_final_s92_try.sh` |  |
| `launch_final_s94.sh` |  |
| `launch_final_s95.sh` |  |
| `launch_final_s95a.sh` |  |
| `launch_final_s95b.sh` |  |
| `launch_final_s95c.sh` |  |
| `launch_final_s95t.sh` |  |
| `launch_final_s96.sh` |  |
| `launch_nb.sh` |  |
| `launch_nb_final.sh` |  |
| `launch_poolcheck.sh` |  |
| `launch_prep_test.sh` |  |
| `launch_quick_s95a.sh` |  |
| `launch_quick_s95b.sh` |  |
| `launch_quick_s95c.sh` |  |
| `launch_verify_s96.sh` |  |
| `make_final.py` | Reproducibility folder of a final stroke file that adds independent members to the s52a1 composition (tooling only, not shipped). python make_final.py <name> '<json>' json: {"imembers": [[run, pipeline, weight], ...], independent members appended to the six te |
| `make_nb.py` | Writes the two reproducibility notebooks (tooling only, not shipped). Cells hold code only, without comments. python make_nb.py <repro_root> |
| `make_nb_v1.py` | Writes the two reproducibility notebooks (tooling only, not shipped). Cells hold code only, without comments. python make_nb.py <repro_root> |
| `make_s75.py` | Reproducibility folder + notebook of the final stroke file of 12-20 (tooling only, not shipped). python make_s75.py <name> Starts from repro/s52a1_with_strokes (models, lineage, pipelines, fusions); adds the independent member i02_s201, the per-row confidences |
| `make_s90.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with track-edge strips (tooling only, not shipped). python make_s90.py <name> [x09] Starts from repro/s52a1_with_strokes (models, lineage, pipelines, fusions); adds the independent mem |
| `make_s91.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with track-edge strips (tooling only, not shipped). python make_s91.py <name> [x09] [x06] Starts from repro/s52a1_with_strokes (models, lineage, pipelines, fusions); adds the independe |
| `make_s92.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with split track edges, exact-copy scans and the larger stroke budget (tooling only, not shipped). python make_s92.py <name> [x09] [x06] env: ART_NAME, SPLIT_CUT, WX, WIDE, KFILE (stro |
| `make_s93.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with split track edges, exact-copy scans and the larger stroke budget (tooling only, not shipped). python make_s93.py <name> [x09] [x06] env: ART_NAME, SPLIT_CUT, WX, WIDE, KFILE (stro |
| `make_s94.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with split track edges, exact-copy scans and the larger stroke budget (tooling only, not shipped). python make_s94.py <name> [x09] [x06] 12-20 08:00: the keep/drop models learn from b1 |
| `make_s95.py` | Reproducibility folder + notebook of the final stroke file of 12-20, method with split track edges, exact-copy scans and the larger stroke budget (tooling only, not shipped). python make_s95.py <name> [x09] [x06] 12-20 11:00: the keep / drop scores of all memb |
| `pack.py` | Builds the code folders of the two reproducibility notebooks (tooling only, not shipped). For every shipped Python file: explicit path rewrites (each asserted to match the expected number of times), then removal of all comments, docstrings and bare string stat |
| `pack_final.py` | Packs the scripts of the final stages (repeated tracks, agreement / confidence sidecars, rankers, selectors, build) into <code folder>/final (tooling only). python pack_final.py <code folder> |
| `pack_gpu.py` | Adds the GPU / preparation side to a notebook's code folder (tooling only, not shipped). python pack_gpu.py <notebook folder> |
| `poolcheck.py` | runs the package's own keep / drop step (final/pool.py: fold 0 and the model of all wells) on the tables of the final run, output in a separate folder, and compares the scores with those used in the final file |
| `prep_quick.sh` | prep_quick.sh <new package name> : fills the work folder of a new package run with the finished, identical intermediate results of the run of final_s92 |
| `prep_test.py` | cells 0-1 of the package notebook, then its data preparation from the raw competition files (what RUN_PREP = True does) |
| `run_build_only.py` | only the build cell (14) of a package notebook on the finished intermediate results of its work / tmp folders: definitions from cells 0-5 and 7, the needed assignments of cells 11-13, then cell 14 (tooling only) |
| `run_nb.py` | Executes the code cells of a notebook in order in one namespace (tooling only, not shipped). python run_nb.py <notebook.ipynb> [first_cell] [last_cell] |
| `run_nb_par.py` | Executes a package notebook like run_nb.py, but re-uses finished results of an identical earlier run that prep_quick.sh has put in place (tooling only, not shipped). python run_nb_quick.py <notebook.ipynb> [first cell] [last cell] env QUICK_X09=1: also skips t |
| `run_nb_quick.py` | Executes a package notebook like run_nb.py, but re-uses finished results of an identical earlier run that prep_quick.sh has put in place (tooling only, not shipped). python run_nb_quick.py <notebook.ipynb> [first cell] [last cell] env QUICK_X09=1: also skips t |
| `start_s90.sh` |  |
| `start_s91_try.sh` |  |
| `start_s92.sh` |  |
| `start_s95a.sh` | dress rehearsal (version A): pooled model with x09's wells from the GPU (pools/r1), then the notebook with the finished steps of final_s92 |
| `start_s95b.sh` | version B: pooled keep / drop model with the unseen wells of x09 (b09-b11) and x06 (b06-b08); finished steps of final_s92 are re-used |
| `start_s95c.sh` | version C: as version B + x03's unseen test-like wells, 1,600 trees; independent steps side by side (run_nb_par.py) |
| `start_s96_build.sh` |  |
| `tidy.py` | Tidy-up of redundant large files (tooling). Writes a plan; with --delete removes exactly the planned items and logs them. python tidy.py plan -> /workspace/rogii/progress/tidy_1215_plan.tsv python tidy.py delete -> deletes the plan's items, log /workspace/rogi |
| `upload_artifacts.sh` |  |
| `upload_artifacts_v2.sh` | 12-19: the 12-15 artifacts dataset (55k small files, zipped directories) never became available on Kaggle (403 after 4 days). |
| `upload_datasets.sh` |  |

## `research/experiments/package_drafts` (13 scripts)

| Script | What it does |
|---|---|
| `s91_try/code/final/alt_sel.py` |  |
| `s91_try/code/final/alt_var.py` |  |
| `s91_try/code/final/mask_score.py` |  |
| `s91_try/code/final/repfix.py` |  |
| `s91_try/code/lib/guard.py` |  |
| `s91_try/code/tools/stage2.py` |  |
| `s94/code/final/alt_var.py` |  |
| `s94/code/final/mask_score.py` |  |
| `s94/code/final/repfix.py` |  |
| `s94/code/lib/guard.py` |  |
| `s94/code/tools/stage2.py` |  |
| `s95/code/final/pool.py` |  |
| `s95/code/lib/guard.py` |  |

## `research/experiments/repeated_tracks` (69 scripts)

| Script | What it does |
|---|---|
| `border_all.py` | exact left border and period of every flagged repeated-track scan (column-wise match), compared with the rule's x_off / P |
| `build_fix.sh` | 12-19: test file = production per-mode build + single-copy override for the wells listed in $1 (one id per line), replicas into |
| `cmp_sub.py` | Which wells differ between two submission zips: cmp_sub.py <zip A> <zip B> (streams both files, row by row) |
| `eval_fcpu.sh` | 12-19: held-out evaluation of the single-copy run computed on CPU (7 flagged b12 wells). |
| `eval_gate.sh` | 12-19: held-out evaluation of the gated single-copy table (7 flagged b12 wells), replicas into all copies, left trim 30. |
| `exact_rep.py` | 12-20: scans whose two neighbouring blocks are exact copies but that the whole-width rule misses: left border of the first copy and period from the column-wise match. exact_rep.py <test/train> <localp table> <out json> rule: match >= .99 both ways, excess over |
| `fix24.sh` | 12-19 20:50: gated single-copy override for ALL flagged test wells from the GPU run (tag fmask); then the test file. |
| `fix26.sh` | 12-20: adds the two test scans (and f2091ad8 on held-out) of the weaker-repetition rule to the single-copy override:  dup/fix26/{npz links}, fix26_test.parquet (26 wells), fix8_b12.parquet |
| `fix27.sh` | 12-20: single-copy override with the exact-copy rule: 25 scans as before + 989d9497 (missed by the whole-width rule) + 4e50b900 (its copies start at column 455, not 110):  dup/fix27/{npz links}, fix27_test.parquet, wells_test_27.txt |
| `gate.py` | 12-19: family gate for the single-copy run. For every candidate of the single-copy fused table: g = mean over the six members of the best two-copy (original image) first-stage probability among that member's candidates that match it after folding modulo P (>=  |
| `gate33.py` | gate of the single-copy run on the 33 new scans (one model: x09): g = best two-copy probability of the same curve folded modulo P. Writes tables gated at several strengths. |
| `gate_table.py` | 12-19: gated single-copy table: a candidate stays kept (f >= tau) only if the original two-copy first stage is confident about the same curve (gate g >= gmin, from gate.py); a window left without a kept candidate keeps its candidate with the largest g (lifted  |
| `geomscan.py` | 12-19: test-side anomaly scan of the KEPT candidates (production per-mode tables, after fill): per well the share of kept candidates whose path jumps a lot between consecutive rows (>= 20 jumps of > 120 px) or spans > 70 % of the image width. |
| `localrep.py` | 12-20: LOCAL repeated tracks: two neighbouring blocks [x0, x0+P) and [x0+P, x0+2P) with the same ink, anywhere in the scan. localrep.py <test/train> -> local_<which>.parquet 5 bands of 1,024 rows, bit-packed ink (min channel < 150) without frame / grid columns |
| `localrep2.py` | 12-20: LOCAL repeated tracks: two neighbouring blocks [x0, x0+P) and [x0+P, x0+2P) with the same ink, anywhere in the scan. localrep.py <test/train> -> local_<which>.parquet 5 bands of 1,024 rows, bit-packed ink (min channel < 150) without frame / grid columns |
| `lr2_train.sh` |  |
| `lr_train.sh` |  |
| `make_masked.py` | 12-19: single-copy versions of the repeated-track scans: everything right of the first copy (x >= x_off + P + 3) painted white. Same id, same size, written to dup/store/<id>.rgz (the production store is not touched). |
| `mask_eval.sh` | 12-19: held-out evaluation of the single-copy run (7 flagged b12 wells replaced; replicas into all copies), two edge settings. |
| `mask_jobs.sh` | 12-19: single-copy inference of the 31 repeated-track wells with the six test-adapted members, on GPU 2 right after the |
| `mask_pipe.sh` | 12-19: CPU side of the single-copy run for dump tag $1: per member merge -> candidate table -> keep/drop scores; then the |
| `mask_score.py` | Keep/drop scores for the single-copy candidate table of one member: mask_score.py <mask merged dir> <member's own held-out merged dir> <member's production model> test wells: the production model; held-out (b12) wells: a model fitted on the member's held-out t |
| `peek_test.py` |  |
| `period.py` | 12-19: horizontal self-repetition of scans ('the same track printed side by side'), fast version. Per scan: 3 bands of 1,024 rows (25 / 50 / 75 % of the height), dark-ink map (min channel < 128) without columns / rows that are ink in > 60 % (frames, grid), row |
| `run_cpu_d10t.sh` |  |
| `run_cpu_d10x.sh` |  |
| `run_cpu_d11h.sh` |  |
| `run_cpu_d12t.sh` |  |
| `run_cpu_e22t.sh` |  |
| `run_cpu_g31t.sh` |  |
| `run_ex3_d10t.sh` |  |
| `run_ex3_d10x.sh` |  |
| `run_ex3_d11h.sh` |  |
| `run_ex3_d12t.sh` |  |
| `run_ex3_e22t.sh` |  |
| `run_ex3_g31t.sh` |  |
| `run_ex4_0.sh` |  |
| `run_ex4_1.sh` |  |
| `run_ex4_2.sh` |  |
| `run_ex4_3.sh` |  |
| `run_ex4_4.sh` |  |
| `run_ext_d10t.sh` |  |
| `run_ext_d10x.sh` |  |
| `run_ext_d11h.sh` |  |
| `run_ext_d12t.sh` |  |
| `run_ext_e22t.sh` |  |
| `run_ext_g31t.sh` |  |
| `run_fcpu.sh` |  |
| `run_fex3.sh` |  |
| `run_fext.sh` |  |
| `run_fmask.sh` |  |
| `run_fstand.sh` |  |
| `run_fucpu.sh` |  |
| `run_fvcpu.sh` |  |
| `run_ucpu_d10t.sh` |  |
| `run_ucpu_d10x.sh` |  |
| `run_ucpu_d11h.sh` |  |
| `run_ucpu_d12t.sh` |  |
| `run_ucpu_e22t.sh` |  |
| `run_ucpu_g31t.sh` |  |
| `run_vcpu_d10t.sh` |  |
| `run_vcpu_d10x.sh` |  |
| `run_vcpu_d11h.sh` |  |
| `run_vcpu_d12t.sh` |  |
| `run_vcpu_e22t.sh` |  |
| `run_vcpu_g31t.sh` |  |
| `viz_ann.py` | Annotation overlay on labelled scans of the repeated-track family: viz_ann.py <wid:y0[:rows]> ... -> fx/viz/ann_<wid>_<y0>.png left: the scan, right: the scan with the annotated curves (one colour each) and the zone (grey band limits). |
| `viz_sub.py` | Before / after overlay of two submission files on a scan window: viz_sub.py <zipA> <zipB> <wid:y0[:rows]> [<wid:y0[:rows]> ...] Draws exactly what the files contain (official parser); one colour per curve; output fx/viz/sub_<wid>_<y0>.png |
| `viz_test.py` | Overlay of the built curves (base decode, with / without the repeated-track repair) on a test scan window. viz_test.py <wid> <y0> [rows=900] |

## `research/experiments/side_tests` (2 scripts)

| Script | What it does |
|---|---|
| `ribbon_zs.py` | generated by tools/mkrun.py - job entry for the shared GPU host process |
| `text_val.py` | generated by tools/mkrun.py - job entry for the shared GPU host process |

## `research/experiments/strokes_and_test_adaptation` (90 scripts)

| Script | What it does |
|---|---|
| `arm_eval.sh` | Overnight evaluation of the self-training arms as their dumps land (CPU): keep/drop fitted on b12 (held-out CV) and |
| `arm_eval2.sh` | Evaluate every yardstick arm as soon as its dumps land (any order): b12-fitted keep/drop (held-out CV) applied to the 925 |
| `arm_eval_bp.sh` | Overnight evaluation of the self-training arms as their dumps land (CPU): keep/drop fitted on b12 (held-out CV) and |
| `arm_eval_r1.sh` | Overnight evaluation of the self-training arms as their dumps land (CPU): keep/drop fitted on b12 (held-out CV) and |
| `autosubmit_1214.sh` | Checked automatic uploads for 2026-12-14 (5 slots), after the 12-13 pivot (round 2 dropped: one member swapped in cost -0.28 pt |
| `autosubmit_1215.sh` | Checked automatic uploads for 2026-12-15 (5 slots): whole-chain reads (board noise for member changes is +-0.0007-0.0010, so a |
| `autosubmit_1216.sh` | Checked automatic uploads for 2026-12-16 (5 slots): final candidates and the stroke-budget probe. Board 12-15: round-1 five K3.5 |
| `big_build.sh` | Large test-adapted fusion from whole chains (12-14):  big_build.sh <name> "<chains>" "<K list>" |
| `big_s57.sh` |  |
| `big_s62.sh` |  |
| `big_s63.sh` |  |
| `build_1216_prep.sh` | 12-16 prep (CPU): (1) s52a1 (round-1 five + d10x, the best public file 0.9128) at K4.2; (2) K5 stroke-budget probe on t + x (10 members). |
| `build_test.bak_0230.py` | G-track test-file builder: submission 15's test frame (diag/shared/best_test dumps, fused_fill.parquet column f, tau 0.35) plus one re-drawing spec of diag/L1_metric/variants_v2.py, for ALL 1,000 test wells, in sample_submission order. Every well is checked wi |
| `build_test.bak_1650.py` | G-track test-file builder: submission 15's test frame (diag/shared/best_test dumps, fused_fill.parquet column f, tau 0.35) plus one re-drawing spec of diag/L1_metric/variants_v2.py, for ALL 1,000 test wells, in sample_submission order. Every well is checked wi |
| `build_test.py` | G-track test-file builder: submission 15's test frame (diag/shared/best_test dumps, fused_fill.parquet column f, tau 0.35) plus one re-drawing spec of diag/L1_metric/variants_v2.py, for ALL 1,000 test wells, in sample_submission order. Every well is checked wi |
| `cmp_dd.py` | Paired comparison of dedup variants with s33's version: b12 (production tables) and the 925 unseen-template wells (hf_r0 tables). |
| `d10u_probe.sh` | Board probe for round 2 (12-13): the round-1 fusion with d10u (round 2, bundle-treated) in place of d10t; per-mode file at s43b's |
| `d10v_eval.sh` | d10v (= d10t + 6k on pseudo/s40_carve_pm, test wells x4 instead of x2) in place of d10u in the round-2 fusion: single pipeline, |
| `data.bak_1710.py` | Training / validation data: crops of the scans with every annotated curve as per-row intervals. A sample is a full-width (or x-cropped when the scan is wider than the bucket) window of `crop_h` rows: img uint8 (H, W, 3) white padded lohi float32 (K, H, 2) per- |
| `dc/run.sh` |  |
| `decomp.py` | Loss decomposition of a stroke-builder variant on the 415 held-out wells (b12), per window as the metric scores it. For every window: S, annotated curves G, predicted curves K, pairs, missed, spurious, and P / R / F of every counted pair. 1 - S = [missed + spu |
| `decomp2.bak_1655.py` | Taxonomy of missed and spurious curves on the 415 held-out wells (b12), per window as the metric scores it. spurious p: dup = lies on a PAIRED annotation (P >= 0.5 against it) -> a duplicate / fragment of a matched curve frag = lies on an UNPAIRED annotation ( |
| `decomp2.py` | Taxonomy of missed and spurious curves on the 415 held-out wells (b12), per window as the metric scores it. spurious p: dup = lies on a PAIRED annotation (P >= 0.5 against it) -> a duplicate / fragment of a matched curve frag = lies on an UNPAIRED annotation ( |
| `dot_feats.py` | G1 learned re-drawing, step 1: one row per candidate sweep row ('dot' site) on the 415 held-out wells, with features and a hit label. Sites = the rows the dot rule may use for a kept candidate (fused score >= 0.35, production decode): interval width > 3 px, >= |
| `dot_oof.py` | G1 step 2: out-of-fold probability that a stroke site lands within 4 px of an annotation (dots_b12.parquet, 415 held-out wells). 5 folds by well (md5 hash), LightGBM trained on a subsample of the other folds, predicted on every site of the held-out fold. Label |
| `g_build.sh` | g chain (12-14): round-1 recipe at HALF the dose - 4k steps (round 1: 8k) from *_cst on pseudo/s24_carve_t (test x2; d11g on |
| `hf_score.py` | Official per-well scores of a decoded candidate table on an arbitrary set of LABELLED wells (yardstick: the 925 wells of the 184 held-out families; check: the 415 b12 wells must reproduce the known numbers). SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=... bash cp |
| `infer.bak_0545.py` | Inference: scan -> metric windows -> CurveFormer -> per-window curve candidates (dumped) -> polylines. GPU stage (`predict_wells`, runs as a job in the GPU host process): for every 1600-row metric window of a well the model sees the window plus `pad` rows of c |
| `inkcarve_val.py` | Ink-carve validation on the held-out 1-bit wells (b12, real annotation available). Round-1 test-focused training cost 1-bit wells coverage (taxonomy: missed curves with no prediction 1.39 -> 1.92 pt on b12 bw), consistent with pseudo-labels that train never-pr |
| `join_feats.py` | G2 learned joins, step 1: every jump segment (/dx/ > 64 px between consecutive rows) of the kept candidates when the production decode joins every jump (max_jump 4000, max_gap 8, tau 0.35), on the 415 held-out wells (or test wells: features only). Label: >= 80 |
| `join_oof.py` | G2 step 2: out-of-fold probability that a jump segment is a true join (joins_b12.parquet), 5 folds by well (md5). |
| `k_build.sh` | k chain (12-14): a SECOND half-dose chain - 4k steps from *_cst on pseudo/s24_carve_t (test x2; d11k on s24_carve without boost), |
| `low_floor.py` | Diagnostic: are never-proposed annotated curves present BELOW the dump floor (0.05)? d10_cst re-dumped on 45 b12 wells with keep_p 0.001 (runs/d10_cst/pred_flow). For every never-proposed curve-window (class 'none' in dc/missfeat_b12.parquet) the best F of any |
| `m_build.sh` | m chain (12-15): another replicate of the round-1 recipe (8k steps from *_cst on s24_carve_t, test x2; d11m on s24_carve |
| `miss_cov.py` | Diagnostic: annotated curves missed by the kept set - were they proposed at all? Per window: kept curves (score >= 0.35, production matching) -> missed annotations; for each missed annotation the best F reached by ANY single candidate of the dump (score >= flo |
| `miss_feat.py` | Diagnostic: what do annotated curves look like that the first stage never proposes? Per window of every b12 well: annotated curves G, kept curves (production, j512 decode), all candidates (score >= 0). Class of each annotated curve-window: paired / dropped (so |
| `n_build.sh` | n chain (12-15): another replicate of the round-1 recipe (8k steps from *_cst on s24_carve_t, test x2; d11n on s24_carve |
| `next_scan.sh` | runs after the current byte scan: dots on the widest rows, decimal base, integer strokes |
| `next_scan2.sh` | after var_wide2: recall-oriented decoding combined with the byte-efficient strokes (precision is now bought by the strokes) |
| `next_scan3.sh` | after var_k45: weight-aware stroke allocation (K scaled by (29 / windows of the well)^wgam, optionally by the window's curve count) |
| `permode_build.sh` | Per-mode fusion build: wells of MODES (default bw,pal) take the alternative fusion NAME (e.g. s35_d12s), all others s24. |
| `prod_eval_all.sh` | Production retrains on the s24 hard-well labels, evaluated as they land: single pipeline (b12 CV + test side), then the |
| `prod_eval_d11h.sh` | d11h (d11 + 8k steps on the s24 hard-well labels, no boost): single pipeline + s24 fusion with d11h for d11 (held-out), per mode |
| `prod_eval_d12h.sh` | d12h (d12_cst + 13k steps on the s24 hard-well pseudo-labels): single pipeline, then the s24 fusion with d12h in place of d12 (held-out only) |
| `prod_eval_d12s.sh` | Production specialist d12s (d12 + bw/pal x4 + s24 hard-well labels): single pipeline, s24 fusion with d12s for d12 (held-out), |
| `provenance.py` | Provenance of a fusion (12-14, reproducibility handover): for every member of a member file (pkg/mf_*.txt) -> its merged pipeline dir -> the run(s) behind it -> each run's cfg.json init chain (recursively) and pseudo-label set. Prints a tree and writes progres |
| `ps24.sh` | Pseudo-label sets from the CURRENT best fusion (s24 = base of s32/s33): b12 out-of-fold fused scores + test fused scores (with fill) |
| `ps40.sh` | Round-2 pseudo-labels (12-13): from the 5-member test-focused fusion s40_tfocus for rgb / rgba / pal / gray wells, from s24 for 1-bit |
| `ps50.sh` | Round-3 pseudo-labels (12-13): from the round-2 test-focused fusion s50_tf2 for rgb / rgba / pal / gray wells, from s24 for 1-bit |
| `q_build.sh` | q chain (12-14): round-1 recipe at a QUARTER of the dose - 2k steps from *_cst on pseudo/s24_carve_t (test x2; d11q on s24_carve |
| `repfix.py` | 12-19: repeated-track wells ('the same track printed side by side', period P px along x; table from dup/period.py). Two label-free repairs on the window dicts (before decoding): 1. unfold - a candidate whose row centres flip between copies (>= JMIN consecutive |
| `repfix_bak0533.py` | 12-19: repeated-track wells ('the same track printed side by side', period P px along x; table from dup/period.py). Two label-free repairs on the window dicts (before decoding): 1. unfold - a candidate whose row centres flip between copies (>= JMIN consecutive |
| `s2_curve.py` | Learning curve of the keep/drop stage on the held-out wells: is it data-limited? 5-fold GroupKFold by well (as production); inside every training fold only a fraction r of the wells is used (3 seeds for r < 1). Held-out folds are scored with the official metri |
| `s51_ten.sh` | 10-member test-focused fusion (12-13/14): the five round-1 members (d10tr53fh, d11h, d12t, g31t, e22t) together with the five |
| `s62_k5.sh` | 20-member ensemble (s62_txmn) at K5: waits for big_build's test-side fusion, then one per-mode build at K5.0. |
| `shape_corr.py` | Diagnostic: are kept-but-unannotated curves 'backup' copies (same shape, other scale) of another kept curve? For every window of the b12 best fused table: kept candidates (f >= 0.35), centre trajectory x(row) from the dump; for each kept candidate the max /Pea |
| `spur_edge.py` | Spurious predictions by how much of their window length lies inside the zone (beside-zone pokes vs in-zone curves). For every window: predicted curves that count (>= 50 px in the zone) and are unpaired; in-zone share = counted in-zone points / all points of th |
| `targets.bak_1715.py` | GPU-side targets and augmentation. rasterize(lohi, H, W) per-curve masks from per-row intervals (a curve is the set of pixels lo[y]-hw <= x <= hi[y]+hw, dilated by `vdil` rows so that horizontal sweeps are as thick as vertical strokes) zone_mask(zone, nz, H, W |
| `tax_d10u.sh` | Where does d10u lose? Loss taxonomy (decomp2.py, j256 decode, no strokes) on b12 for the round-1 fusion s40_tfocus and for the same |
| `tf2_build.sh` | Round 2 of test-focused self-training (12-13): d10u (geometry, bundle-treated), d12u, d11u, e22u, g31u (6k steps from the round-1 |
| `tf3_build.sh` | Round 3 of test-focused self-training (12-13/14): d10w, d12w, d11w, e22w, g31w = 6k steps from the round-2 members on |
| `tf5_permode.sh` | After tfocus_build.sh's full 5-member test-focused fusion (fs/s40_tfocus): two per-mode files (1-bit wells from s24, other modes |
| `tfocus_build.sh` | Test-focused self-training round of the production fusion (12-12): members d10t (geometry, bundle-treated), d11h, d12t, g31t, e22t |
| `tfocus_partial.sh` | Intermediate all-in file: full test-side fusion of the member file written by tfocus_build.sh after its third addition |
| `tools/mk_sol.py` | Solution parquet (id, curves, zone, Usage) for a labelled well set: mk_sol.py <ids parquet> <out parquet> |
| `train.bak_1710.py` | Training loop for CurveFormer. Runs as a job inside the shared GPU host process (a thread of that process), so: * no reliance on sys.argv / __main__, no spawn-based multiprocessing (fork only, workers never touch CUDA); * all logging goes to files in the run d |
| `txy_build.sh` | Combined test-adapted fusion (12-14): round-1 five (t) + x chain (replicates, round-1 labels) + y chain (one round, round-1-fusion |
| `variants_g1.bak_0230.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_0525.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_0555.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1219.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1530.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1610.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1615.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1630.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.bak_1645.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `variants_g1.py` | L1 part 3: post-processing variants of the held-out frame of submission 15, each scored with the OFFICIAL metric (metric.score_per_well, default windows) and compared per well with the unchanged frame. Scores (keep/drop) stay fixed. SUB_NDIGITS=1 FAM_SET=all M |
| `viz_dash.py` | Visual check of the dashed-stroke augmentation on real training crops (before / after), CPU. |
| `viz_miss.py` | Render examples of never-proposed annotated curves (class 'none', on ink >= 0.8, >= 400 px): window crop around the annotation, annotation red, kept curves blue, all dump candidates (any score) thin green. python viz_miss.py <n examples> <out dir> |
| `x_build.bak_1510.sh` | x chain (12-13 pivot): replicates of the round-1 test-focused members with new seeds - d10x, d12x, e22x, g31x from *_cst on |
| `x_build.sh` | x chain (12-13 pivot): replicates of the round-1 test-focused members with new seeds - d10x, d12x, e22x, g31x from *_cst on |
| `y_build.bak_1510.sh` | y chain (12-13): ONE round of the round-1 recipe from *_cst on pseudo/s40_carve_pm (labels of the round-1 fusion; 1-bit from s24): |
| `y_build.sh` | y chain (12-13): ONE round of the round-1 recipe from *_cst on pseudo/s40_carve_pm (labels of the round-1 fusion; 1-bit from s24): |
| `yard_cmp.py` | Paired comparison of a self-training arm against the yardstick R0 (hf_r0) on the 925 held-out-family wells (the arm never saw their labels; hf_stp saw their IMAGES with pseudo-labels) and on b12. python yard_cmp.py <arm> (reads g1/res/yard_<arm>.parquet, yard_ |
| `yard_diag.sh` | Diagnostics on the yardstick (hf_r0 single pipeline, b12-fitted keep/drop): loss taxonomy on the 925 unseen-template wells |
| `yard_diag2.sh` | Missed-curve coverage diagnostic on the 925 unseen-template wells and on b12 with the yardstick model (hf_r0) |
| `yard_driver.sh` | Yardstick driver (CPU): after hf_r0's dumps (fvall, fhf, ftest) -> keep/drop stage fitted on b12 -> official scores of the |
| `yard_driver2.sh` | Yardstick driver v2 (CPU), 12-11 ~17:20: after hf_r0's dumps -> b12-fitted keep/drop applied to the 925 held-out-family |
| `yard_gray.sh` | Re-check the gray-track choices on the 925 held-out-family wells (yardstick hf_r0 single pipeline, its b12-fitted keep/drop): |
| `z_build.sh` | z chain (12-13): one round of the round-1 recipe from *_cst on pseudo/s40_carve_pmu = the y chain's labels (round-1 fusion) with |

## `research/experiments/twins` (1 scripts)

| Script | What it does |
|---|---|
| `rel_b12.py` | Relatives of the held-out wells among the training wells: annotated curves with the same shape over their full extent. Signature: x(y) of a curve resampled to 256 points over its y-extent, standardised. /corr/ >= 0.985 between curves of different wells = the s |
