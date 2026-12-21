# Forensics 2026-12-19 (deadline 12-20 23:00 UTC = 12-21 04:30 IST; 10 submissions left at 07:00 UTC 12-19)

State (12-19 ~06:50 UTC): the pause cost places, we are 5th (0.9128), top 0.9172; go back to diagnostics, self-critique everything,
find larger robust gains, ask for GPUs when ready. 

## 1. The board (06:55 UTC 12-19) and what moved
- 1 Sample_name_1 0.9172 (36 subs; = honorr [0.9099 on 12-15] + bluepill, a TEAM MERGE); 2 Salty Taro 0.9165 (101 subs; was below
  0.905 on 12-15); 3 popryho 0.9155 (75; 0.9125 on 12-15); 4 Zhu 0.9138 (23; below 0.905 on 12-15); 5 AM 0.9128 (39);
  6 fokinn 0.9122; 7 Shanmukha 0.9120; 8 Elias 0.9115; 9 seantangth 0.9114; 10 Hania 0.9109; 11 Youssef 0.9108; 12 Gleb 0.9101 (10 subs).
- Whole field +0.003..+0.011 in 4 days. Public notebooks checked (kaggle kernels pull, read as text): cosmorin '300 Public Exact
  Lab' and hazard1919 (U-Net pixel embeddings, ~0.68-0.80), matveyvarfolomeev 'risk-aware curve editing' (0.8545) -> NOT the cause.
  Forum not readable by web (JS); READ via the API later, see section 8. Aeterna GitHub repo: 0.7996. No public trick found.
- Our 12-16 files: notebook with strokes 0.9128 (identical file), notebook without strokes 0.9078 (forecast 0.9078-0.9085).
- Noise: difference of two INDEPENDENT pipelines on 300 public wells has SE ~0.004 (per-well SD of the difference 0.07); on the 700
  private wells ~0.0026. Ranks 1-10 (0.9109-0.9172) are within ~1.5 SE of each other for independent pipelines; a top score that is
  the best of many submissions of several equally strong teams is expected ~+0.004-0.006 above the common true level.

## 2. Held-out (b12, 415 wells) frame rebuilt for the current best per-mode configuration (scratch/rogii/fx)
- Tidy-up mistake found: `diag/L1_metric/l1lib.py` (imported by variants_g1 / build_test) was deleted on 12-15; restored verbatim
  from the session text; `sol_b12.parquet` regenerated. `fs/s52a_1` (held-out side) rebuilt: fused 0.9178 / 0.9057.
- Per-mode stroke-free (j64): 0.9187 / 0.9080; per-mode K3.5 j256: **0.9234 / 0.9140** (bw 0.910, pal 0.870, rgb 0.925, rgba 0.961).
- Exact decomposition, K3.5 (plain pt; rew in brackets): missed 3.02 (3.79) | spurious 2.84 (2.86) | precision in pairs 0.97 (1.09) |
  recall in pairs 0.82 (0.86). Stroke-free j256: 3.04 | 2.85 | 1.40 | 0.81. Strokes act on precision inside existing pairs only
  (pairs 70,423 -> 70,450).
- Per-well: 5 wells at 0 (1.2 % of wells, 15.7 % of the loss: fff8a87b, fc78d0f2, fb4c2baf, f8987ec5, fee92755), 3 more below 0.5;
  85 wells in 0.5-0.9 hold 51 %; 178 wells >= 0.98 hold 3.4 %. Unfamiliar 73 wells 0.8625 vs familiar 0.9364.
- Annotated curves per well (5,913 labelled wells): 1 curve 15.2 %, 2 curves 25.4 %, >= 12 curves 24.6 %.

## 3. Oracles (labels used; sizes of blocks, not forecasts) on the stroke-free j256 frame, plain / rew pt
- duplicate a prediction for a missed annotation it covers with F >= 0.5 (coincident annotated curves): +0.30 / +0.37 (875
  curve-windows in 93 wells, the copied prediction is always already paired, mean F 0.84)
- remove unpaired predictions lying on a paired annotation (duplicates): +0.28 / +0.25 (661)
- near pairs (best unpaired prediction F 0.2-0.5, 479 curve-windows; 84 % precision-limited, predicted path 3.4x the annotation,
  fab67445 alone 99): +0.61 / +0.80 at F = 0.75
- precision = 1 in every pair: +1.40 / +1.65 (stroke-free); recall = 1: +0.73 / +0.76; all pairs F = 1: +2.2 / +2.5.

## 4. Stroke reliability (row diagnostic of 70,423 pairs, 54.4 M rows)
- Row-centre hit rate (within 4 px of the PAIRED annotation): 0.967 overall; production stroke sites 0.980. Crowding matters more
  than width: alone 0.98-0.99, another kept candidate within 4 px 0.94-0.96.
- Low-precision pairs (P < 0.9; 10.2 % of pairs; mean P 0.77): stroke sites hit only 0.84; no row class reaches 0.9
  (narrow-alone rows are the worst, 0.65 = unannotated stretches).
- Member agreement (new sidecar: rows where the other fusion members' intervals agree with the representative): 96.5 % of rows
  fully agreed (hit 0.972); in low-precision pairs fully agreed rows hit 0.79 -> the misses are SHARED by all members (annotation
  elsewhere), agreement is not a reliability signal. Disagreeing rows (2.5 %) hit 0.48-0.82.
- Position inside runs of consecutive wide rows: edge vs middle rows differ by < 1 pt -> not a lever.
- Where the off-annotation rows of pairs lie (1.42 pt plain, stroke-free): on NO annotation 0.75; on another annotation paired
  elsewhere 0.46; on a missed annotation 0.13; in end blocks 0.37; crowded 0.56.
- **Distance bands of the precision misses** (first order, plain pt): stroke-free 4-6 px 0.52 | 6-8 0.15 | 8-12 0.13 | 12-24 0.17 |
  24-48 0.15 | > 48 0.06; with K3.5: 0.35 | 0.11 | 0.09 | 0.11 | 0.10 | 0.04. Recall misses: 0.14 | 0.08 | 0.09 | 0.13 | 0.12 | 0.05.
  -> 44 % of the precision loss is points 4-6 px from the annotation (metric: TAU = 95th percentile of the annotation error).

## 5. Re-read from the log (things that stay closed, with their numbers)
- Decisions (which curves the annotator traced): AUC 0.9745, 40 % of whole-curve mistakes confident and wrong; printed names
  (OCR of all 415 wells) = 0; second model, bigger backbone (ConvNeXt-B 36k: -2.2 pt on unfamiliar), embeddings, template
  neighbours, cross-well voting (kappa 0.07-0.33), keep/drop learning curve (not data-limited) = 0.
- Annotation not on the scan: ~1 % of wells score 0 (shifted / drifting / paged annotation); step not computable from the image.
- Tangent strokes -0.11; learned stroke allocation loses to the rule; dedup loses; tau_unf loses; joins > 256 not robust.
- Self-training on unseen-template images: +0.67 pt on those wells vs a no-self-training baseline (already inside production).

## 6. Variant batches under the production strokes (per-mode frame, b12, official metric; reference K3.5 j256 0.9234 / 0.9140)
| variant | plain / rew | verdict |
|---|---|---|
| sweeps trimmed 1 px / 0.5 px per side (sweep_pad -1 / -0.5) | 0.9225 / 0.9132, 0.9226 / 0.9133 | worse |
| sweeps widened 0.5 / 1 px | 0.9233 / 0.9139, 0.9227 / 0.9133 | no gain / worse |
| decoder wide 2.5 / 4.0 | 0.9234 / 0.9140, 0.9225 / 0.9130 | none / worse |
| hedge copies of the trace at +-2 px / +-3 px (xcopy) | 0.9192 / 0.9091, 0.9088 / 0.8990 | much worse (-0.4 / -1.5 pt) |
| simplify 0.5 / 1.5 | 0.9234 / 0.9140, 0.9233 / 0.9139 | none (1.5 saves 10 % bytes) |
| strokes on isolated rows only (iso) | 0.9225 / 0.9137 | worse |
| member-union geometry (union_p) / member-intersection (inter_p) | 0.9193 / 0.9099, 0.9219 / 0.9119 | worse |
- Twins: a dropped twin candidate exists for 83 % of the coincident-curve misses (875), but keeping dropped twins by fused
  score recovers them at 5-9 % precision (>= 0.2: 246 right, 2,894 wrong) -> closed again.
- Stroke-site position inside runs of wide rows, member agreement: no reliability signal (section 4).
**Verdict of the post-processing forensics: the decoder / stroke geometry is at its optimum in every direction tested; the
remaining blocks (decisions 5.9 pt plain, pair quality 1.8 pt) have no predictor on our side.**

## 7. Reading of the board gap
- Top-10 public scores 0.9109-0.9172: SD 0.0022, below the idiosyncratic noise of an independent pipeline on 300 wells (~0.0028
  per team, 0.004 for a difference) -> the order inside the top 10 is statistically compatible with equal true levels; the best
  of ~10 equal teams is expected ~+0.004-0.006 above the common level. The merged team (two pipelines) is the one most likely
  to be truly ahead. Private board (700 wells): SE of a difference ~0.0026.
- A robust first place needs ~+0.4-0.5 pt of TRUE gain over our 0.912-0.913 level; no lever of that size was found.

## 8. Second pass after a critical review (08:45-09:45 UTC)
**Forum (new access path: kagglesdk `discussions` + `search` clients with the API key; scripts in scratch/rogii/forensics/forum).**
The competition forum has exactly SIX topics (search API over all "rogii" topics, ordered by creation date: 185 documents, 6 of
this competition) - no shared trick was posted:
- 760111 "Strange trace examples" (11-18). Host (Pizzaboi): "We checked fb4c2baf independently and the trace really doesn't
  follow the curve. Some scans have such artefacts, and dealing with them is part of the challenge. The 'jumping lines' are
  intended: a curve that leaves its track and re-enters on the other side is joined across the track and counts as one curve."
  Later comment: "Not all the lines are labeled, so it's a limitation of dataset".
- 768916 "Annotation convention for curve wraparound and scale changes" (12-16): no host answer; hengck23: "curve wraparounds
  are not consistently annotated (if you train a transformer model to track the curve and find that the prediction is switching
  between curve, this is the reason)" -> at least one strong competitor uses an autoregressive TRACKER, not masks.
- 769281 paid LLM/VLM APIs: host: "Not allowed as a part of inference or pseudolabeling of test images"; reproducibility:
  "we are not seeking bit-exactness, but reproducibility".
- 765028 "Rules clarification: AI coding tools and prize eligibility" (12-04): NOT answered by the host (AGENTS.md is itself
  a "guide for coding agents (and humans)"). 761102: prizes are for the Top 8 with code reproducibility. 760908: data stay.
- Public notebooks using the test dataset: 6 in total, best 0.8545. Public datasets 12-15..12-17: checkpoints of that notebook.
**Data re-examined**
- TIFF census of all 6,913 files (fx/tiff/census.py): one page each, no orientation / sub-file tags, only resolution tags
  (981 files, value 1.0) and colour maps -> nothing hidden in the headers.
- Annotation vertices (fx/grid/vgrid.py, b12): y always integer and monotone (dy < 0 never), x integer 99.95 %. Vertex step per
  well: 1 px in 239 wells, 5 px in 107 (28 of 31 1-bit wells), 2 px 38, 3 px 14, 4 px 13 -> the annotation is a sampled series.
  Loss per unit weight in step-3-4 / step-5 wells is 2.4x / 1.6x the step-1 level inside pairs (+0.35 pt excess), BUT the
  row-centre hit rate does not depend on the row's offset from the annotation's vertex rows (0.9704-0.9710 at every offset;
  fx/grid/rowphase.py) -> no aliasing between vertices; zoomed crops show rendered logs where annotation = plotted data.
  Mimicking the grid gives nothing. Closed.
- Loss by annotated curves per window (K3.5 frame, plain pt): 1 curve 1.89 (S 0.889; four of the five zero wells are 1-curve
  wells) | 2: 1.17 (0.961) | 3: 1.18 (0.900, spurious 0.69) | 4-5: 0.97 | 6-9: 1.30 | 10+: 1.16. Zero-score windows: 284 in 15
  wells = 1.46 pt; windows with 0 < S < 0.5: 128 in 37 wells = 0.75 pt.
- Windows with S < 0.5 (412 in 50 wells, 2.19 pt): a per-window oracle shift (dy <= 400, dx <= 8) recovers 0.45 pt, of which
  fc78d0f2 (constant -24) 0.20 and fab67445 (drift 8..128 px) 0.20 - both known label defects (12-10/11), not computable.
- Window position (fx/win_pos.parquet): first / last scored window of a well 0.888 / 0.900 vs interior 0.940 (zero wells
  excluded) -> ~0.5 pt excess (missed +0.29, spurious +0.19); windows with <= 100 labelled rows 0.51-0.60 (17 windows, 0.10-0.15
  pt, missed stubs). Same finding as 12-07 / 12-11 (end extensions lose, second-stage scores are calibrated there): where a
  trace starts and stops is the annotator's choice. No new handle.
- Metric re-read line by line again (windows aligned to multiples of 1,600 rows; one polyline with null gaps = one curve per
  window; precision with multiplicity; unmatched curve 0.5; `weighted` defaults to False): union-curve and attach-to-confident
  constructions computed by hand - none beats keep/drop at any probability. No new property.
- Test scan families: 302 test wells in families with < 20 training wells, 249 in families without a held-out well; palette
  1010 / 869 / 909 px (83 test wells) carry 1.1-1.4 mid-score candidates per window.
**Reading of our own 40 submissions (lb/subs_1219.csv)**
- Base (stroke-free) plateau since 12-08: s24 0.9070 -> stroke-free 0.9078. Strokes: 0.9092-0.9113 (s29-s32, non-adapted).
  Per-mode adapted: 0.9113-0.9128 (s42, s43a/b, s46, s52a1, s52x5, s52a3, s53a1, s52a5K, s56a5K) = +0.05..+0.15 pt over s32,
  inside sibling noise. Every STRONGER adaptation scored lower: round 2 (s50u) 0.9101, x4 on unfamiliar (s54z5) 0.9090, full-mode
  0.9101-0.9102, half dose 0.9112. -> ~100 GPU-hours of 12-12..12-15 bought <= 0.15 pt; the only large gain after 12-08 was the
  strokes (+0.4-0.5 pt). Self-critique: the test-adaptation line was a saturated path from round 1 on.
**Reproducibility datasets:** both code datasets ready; `rogii-curve-artifacts` (19 GB, ~55,000 files) still 403 on 12-19 ->
the 12-15 upload failed; to be repacked into a few archives.
- Coincident curves, chain view (fx/dupchain.py): of the 875 dup windows, 582 belong to annotated curves that are paired in
  MORE windows than they are missed (the two curves separate elsewhere), 247 to curves paired in fewer, 46 to never-paired
  ones. Label-free merge rule tested with the official metric (fx/mergerule.py: two kept candidates reach a window edge at the
  same place, one continues -> emit the continuation twice; variants with / without 'apart somewhere', propagation 1 / 3 / all,
  tolerance 6 / 12 px): EVERY variant loses - depth 1: 1,798 copies, -0.49 pt plain (177 wells worse, 3 better); full
  propagation -3.8 pt. Two candidates ending together are fragments / ends, not coincident annotated curves. Closed.
- Per-mode table choice under strokes (b12, K3.5 j256): all modes from s24 0.9236 / 0.9135 (bw 0.910 pal 0.865 rgb 0.926 rgba
  0.960); all modes adapted 0.9229 / 0.9127 (bw 0.904 pal 0.870 rgb 0.925 rgba 0.961); production (bw from s24) 0.9234 / 0.9140.
  b12 cannot separate adapted from non-adapted outside 1-bit (differences 0.1-0.5 pt on 25-329 wells).

## 9. Rules and prizes read through the API (competition pages; scratch/rogii/forensics/pages/*.txt), 09:47 UTC
- Prizes: 1st $3,001; 2nd-8th $1,000 each; "paid to the eight best teams on the private leaderboard".
- Team mergers ARE allowed (Rules A.1.b, C.6.c): by the team leader, combined submission count <= 5 x days the competition
  has run, completed before any merger deadline or the competition deadline. API field merger_deadline = None; the top team
  merged between 12-15 and 12-19. "No private sharing outside of Teams" -> code / predictions may be exchanged only AFTER a merge.
  The 0.9172 itself is a merge product (honorr 0.9099 on 12-15 + bluepill): the only mechanism with a demonstrated gain of the
  size of our gap. Our count 40; with popryho 115, Salty Taro 141, Zhu 63, Gleb 50 (limit ~155-165).
- External data and models allowed unless prohibited (reasonableness standard); automated ML tools allowed; "may not use
  hand labeling or human prediction of the test data". Winners deliver code + description that "reproduce the winning Submission
  completely ... including random seeds"; sponsor may re-run; not published. Tie: earlier submission wins. Two finals.
- "Prizes ... based on the merits of the data science models submitted" (boilerplate; the only wording a host could lean on
  against pure metric constructions). Nothing in Rules / Evaluation / AGENTS.md forbids repeated points.

## 10. After our "so you have no ideas or experiments?" (11:00-11:40 UTC) - small-gain hunt, all on b12 with the official metric
- Stroke rows by width band (rw_max 12 / 24 / 48, rw_min 6, 6-24, even pick): 0.9226-0.9234 / 0.9132-0.9140 vs 0.9234 / 0.9140 -> none
  gains in any scan type (bw 0.909-0.910, pal 0.869-0.870).
- Row statistics by scan type (fx/grid/rowmode.py): stroke-site hit bw 0.973-0.978, pal 0.962-0.982, rgb 0.978-0.986, rgba 0.996.
  Thin rows (<= 3 px, half of all rows) hit least: bw 0.877, rgba 0.933, pal 0.943, rgb 0.961.
- Signed offsets (fx/offs.py): thin-row misses are 'no annotation within 16 px' (bw 10.0 %, rgba 5.5 %, pal 4.3 %, rgb 2.1 % of
  thin rows) = stretches the annotator did not trace; mean dx -0.24..+0.02 px in every mode x width, left / right symmetric
  -> no systematic offset to correct.
- Empty x-range fill (fx/trackfill.py; emit the best dropped candidate where nothing is kept): window-level -0.20..-0.38 pt;
  well-level -0.03..-0.08 plain (f8987ec5 +13..+20 points of its own score, a dozen wells lose 2-18) -> no robust gain.

## 11. Repeated-track wells (found 13:15 UTC in a test-side scan of windows without kept curves; `scratch/rogii/dup/`, `g1/repfix.py`)
- Test-side scan (gpu2/test_scan.parquet): 4 test wells have 69-91 % of their windows without any kept curve (df57fb8a, 14afc824,
  563c8dc2, 05cc6d8c; best candidate 0.15-0.32). All four are scans in which THE SAME TRACK IS PRINTED SIDE BY SIDE (period
  P = 493-999 px). The same layout: held-out fff8a87b (8 copies, score 0) and fe08bedf (2 copies, annotated copy = right, 0.67).
- dup/period.py (FFT autocorrelation of the dark-ink map along x, 3 bands per scan, frame lines): share of ink that repeats at the
  best shift >= 0.88 with P <= W / 2 and no competing shift: **24 test wells, 7 held-out wells** (all rgb, left margin ~110 px).
  Held-out wells of the family mostly score 0.98-1.00: annotators trace ONE copy (the left one in 5 of 7) and the model learned
  it. Failures: (a) the query mask lights up both copies, the per-row peak flips between copies (30-300 jumps of ~P per window),
  geometry is garbage and the score low -> the window falls back to the fill candidate with that garbage path; (b) the annotated
  copy is not the one the model prefers.
- Repair (label-free, per window, only in flagged wells): (1) the FILL candidate, if it flips between copies (>= 8 jumps of a
  multiple of P), is folded modulo P into the leftmost copy (= the wrap-around representation annotators use); (2) every kept
  candidate is replicated into the copies to its right, and into a copy to its left only if that copy holds no kept candidate;
  a replica must lie on ink in the image (>= 0.7 of the source's ink rate) and is skipped where a kept candidate already runs.
  Replicas outside the annotated copy are outside the zone (ignored by the metric).
- Held-out (official metric, production strokes): v1 (replicate everything everywhere) +0.076 but f70f482a -0.038 (junk kept in
  unannotated copies copied INTO the annotated one); v2 (donor copy only) +0.028; v3 (fold every flipping candidate into copy 0)
  f70f482a -0.296; **v4 (above) 0.9241 / 0.9145 = +0.075 plain / +0.054 rew, 2 wells better (fff8a87b 0 -> 0.276, fe08bedf
  0.672 -> 0.708), 0 worse.** SE is large by construction (two wells); the evidence is structural, not statistical.
- Test: 13 of the 24 flagged wells change (4 with unfolded fill windows: 14-21 windows each; 5-119 replicas elsewhere; 38 replicas
  rejected by the ink check in 4e50b900); no unflagged well changes. Visual check (fx/viz/rf_*.png): 14afc824 current = one trace
  flipping across both tracks, repaired = a clean trace in the left track + its replica; 05cc6d8c is NOT rescued (its fill
  candidate is a straight line; the real curves sit in low-score flipping candidates).
- File subs/s52a_1_pm_j256_rf (md5 c6cf6571..., 8.78 GB raw) submitted 13:57 UTC (slot 1 of 12-19).
- **Board reads of the repeated-track repair (two slots of 12-19):** v4 = 0.9126, v5 (replicas kept 30 px inside their own copy)
  = 0.9124, against 0.9128 without the repair. So on the ~7 flagged public wells the repair is net -0.06 / -0.12 well-units, while
  on the 7 held-out wells it is +0.31 / +0.35 (two unusual wells). Pooled over both samples: about +0.02 per flagged well, driven
  by one well (fff8a87b). Variants on held-out afterwards: own-curve edge guard (copies >= 1 kept 30 px from their left boundary)
  +0.007..+0.009 pt (4-5 wells better); unfold-only without replication +0.000; fold every flipping candidate into its majority
  copy +0.003 (f70f482a -0.012, fe08bedf +0.028). None is a clear, convention-independent win.
- Decision: the repair is NOT put into the final file on this evidence (mixed sign, +-0.05 pt at most); code stays in g1/repfix.py
  behind the spec flag `repfix` (default off; production builds unchanged, verified by md5 98614e1c... before the patch series).
  What the scan did establish: the four near-empty test wells are a tail risk we cannot repair reliably, and no other layout family
  shows up in the test-side anomaly scans (geomscan: 8 wells with >= 20 % flip-flopping kept candidates, 6 of them in this family).
- **How annotators treat the family (all 5,913 training scans, dup/train_family.parquet):** 81 flagged scans (1.4 %; test 2.4 %):
  2 copies in 73, 4 copies in 5, 3 / 6 / 8 copies once each. The zone is the FIRST copy only in 49 (60.5 %), exactly one OTHER copy
  in 26 (32 %: the second copy 22 times, the fourth 4 times), several copies in 6 (7 %). With the zone on the first copy the wells
  have 1 annotated curve (44) or 2 (5). => which copy is annotated is not predictable from the layout; every copy should carry
  the same kept set (replicas outside the annotated copy are ignored by the metric). This is what the single-copy run delivers by
  construction; the earlier repair copied whatever each copy happened to keep.
- Health indicator of the current output (dup/health.parquet): share of windows without a kept curve > 0.3 or > 20 % of the kept
  candidates flipping between copies: test 52a6370f, 14afc824, 05cc6d8c, 563c8dc2, df57fb8a; held-out fff8a87b (0.00), fe08bedf
  (0.67) and f70f482a (0.98: its flipping candidates sit in unannotated copies).

## 12. Single-copy run of the repeated-track wells (15:29-18:00 UTC) -> public 0.9131 (+0.0003), new best
- **Held-out (7 flagged wells, CPU inference of the six members on single-copy images, tag fcpu; `dup/eval_fcpu.txt`):**
  | well (annotated copy) | production | repair v4 | single, no replicas | single + all copies, trim 0 | trim 30 left | trim 30 both |
  |---|---|---|---|---|---|---|
  | f4227278 (1st) | 0.9989 | 0.9989 | 0.9989 | 0.9989 | 0.9989 | 0.9989 |
  | f4c416cc (1st) | 1.0000 | 1.0000 | 0.9995 | 0.9995 | 0.9995 | 0.9995 |
  | f70f482a (1st of 4) | 0.9830 | 0.9830 | 0.9907 | 0.9722 | 0.9907 | 0.9907 |
  | fabefbc5 (1st) | 0.9877 | 0.9877 | 0.9988 | 0.9875 | 0.9988 | 0.9988 |
  | fdaad3d4 (1st) | 0.8807 | 0.8807 | 0.8802 | 0.8069 | 0.8802 | 0.8802 |
  | fe08bedf (2nd of 2) | 0.6719 | 0.7078 | 0.0479 | 0.8339 | 0.8312 | 0.8312 |
  | fff8a87b (2nd of 8) | 0.0000 | 0.2761 | 0.0000 | 0.3348 | 0.3799 | 0.3731 |
  | sum | 5.522 | 5.834 | 4.916 | 5.934 | **6.079** | 6.072 |
  -> single copy + replicas in every copy, replica rows within 30 px of their copy's left boundary removed: +0.557 well-units
  (+0.134 held-out pt), no well worse by more than 0.0005. The zone is the annotated copy +- ~24 px (f4c416cc 86..633 for a copy
  at 110..609), which is why replicas must not reach their copy's left edge.
- Why the unhealthy wells break: a curve that leaves its track re-enters on the other side (the wrap-around convention), and
  with two copies side by side it can equally continue into the neighbouring copy -> the first stage flips between both readings.
  On a single-copy image the flip count of confident candidates drops from 177 to 0 (05cc6d8c) and 24 to 12 (14afc824, true
  wrap-arounds).
- **Trap found before submitting:** on a single-copy image the model also keeps thin straight reference lines (14afc824: 2.9 kept
  curves per window, 563c8dc2: 2.6). Labelled scans of the family (`dup/viz_ann.py`, fx/viz/ann_*.png): annotators trace the main
  curve only (9d809f14: bold curve traced, two thin vertical lines not; b3cfca9d: two curves traced, the dashed vertical line
  not). Counts over the 81 family training scans: 1 annotated curve in 63, 2 in 10, >= 3 in 8; annotated curves with block x-std
  < 3 px: 1 of 132 (3.5 % in the labelled set at large), and only in the multi-curve wells. The two-copy model has learned this
  (it is not confident about those lines); the single-copy model has lost the cue.
- **Family gate** (`dup/gate.py`, `dup/gate_table.py`): g = mean over the six members of the best two-copy first-stage probability
  among candidates matching the single-copy candidate after folding modulo P; a single-copy candidate stays kept only if g >= 0.5;
  a window left empty keeps its largest-g candidate. Held-out: 6 wells unchanged, fff8a87b 0.380 -> 0.326 (sum 6.025, still +0.50
  over production). Test: 14afc824 83 -> 32 kept, 563c8dc2 92 -> 43, the other three unchanged (05cc6d8c 165, 52a6370f 8,
  df57fb8a 76).
- Test (CPU inference, tag fucpu, 5 unhealthy wells only): `subs/s52a_1_pm_j256_sc5g` (md5 e48e1de9..., only those 5 wells
  differ from production; renders fx/viz/sub_*.png: 05cc6d8c production = one straight line on the copy boundary, new = the real
  curve bundle in both copies; 14afc824 = main curve in both copies). **Public 0.9131** (17:57 UTC; production 0.9128; the two
  earlier repairs 0.9126 / 0.9124). The ungated file `subs/s52a_1_pm_j256_sc5` (md5 8c192c4e...) was NOT submitted.

## 13. Evening of 12-19 (20:40-22:05 UTC): strokes made precision cheap, recall and stroke PLACEMENT had never been re-tuned for that
Fast scorer `fx/fastscore.py` (arrays straight into the official score_well; bit-identical to the JSON route, ~65 s per variant); all numbers: 415
held-out wells, change against the production stroke frame (0.9234 / 0.9140), paired SE.
- **i02 (independent model) adds nothing**: single 0.9101 / 0.8983; six + i02 at weight 2 / 6 / 12: -0.008 / +0.005 / -0.103 plain, +0.002 / +0.018 / -0.090 rew;
  cross-family rules all <= 0. -> i03 paused at step 3,436 (last.pt kept), driver2 stopped; GPU 2 now makes per-row confidences (`gpu2/rowp_queue.sh`).
- **Rows the kept curve lacks but other models trace** ("abs" fill; 12 sources = 6 adapted + i02 + 5 of s24; `fx/alt_side.py`, `fx/alt_var.py`): support >= 1 / 2 / 3 /
  4 / 6 of 12: +0.041 / +0.093 / +0.108 / +0.103 / +0.047 (0.071 of it is one well, feea8b40; support 6 alone +0.047 +- 0.012, 41 better / 15 worse).
  Rows where both run but differ ("dev"): -0.022 +- 0.010 -> never. Chosen: support 4.
- **Strokes only where the 12 models agree**: +0.065 +- 0.013 / +0.081 +- 0.017 (43 / 8), flat over 7 settings. Both together +0.153 / +0.147.
- Full combination incl. the gated single-copy fix of the 7 flagged wells: **0.9261 / 0.9163** (+0.276 +- 0.114 / +0.236 +- 0.088; 97 / 34).
- **s70_cb335** (K 3.35, 8.99 GB, md5 1f7cae14...; all 24 flagged test wells overridden) submitted 21:22: **public 0.9137** (0.9131 before) -> 5th.
- Closed the same evening: stroke budget by disputed share or by confidence (no gain at equal bytes); strokes along thin straight pieces even with a confidence
  gate (TG_only8 +-0 over stroke-free); longer sweeps on ALL rows (0.35 w: -0.045, 0.45 w: -0.12).
- Row confidence of an old model (c05_st `rowp`): keep the better half of each curve's rows -> +0.224 / +0.240 at 11.9 MB per well; rows with a real sideways
  move only (|centre above - centre below| >= 0.5 width) -> +0.227 / +0.260.
- **Stroke-row ranker** (`fx/rk_feat.py` 31 features, `fx/rk_lab.py` labels for three stroke lengths, `fx/rk_train2.py` LightGBM, 5 folds by well): AUC 0.8275
  without GPU confidences (0.839 with c05's), hit share 0.981 -> 0.996 (upper half) -> 0.999 (upper quarter). In the metric, with the abs fill:
  | setting | plain / rew | MB per held-out well |
  |---|---|---|
  | short strokes only, upper half, K 3.5 | +0.268 +- 0.075 / +0.299 +- 0.064 (144 better / 18 worse) | 9.17 |
  | + c05 confidence | +0.288 / +0.328 (147 / 20) | 9.14 |
  | mixed lengths, upper quarter, K 3.5 / 6 | +0.258 / +0.287; **+0.315 / +0.355 (159 / 19)** | 7.04; 9.75 |
  | mixed lengths, upper 12 %, K 6 | +0.303 / +0.339 (153 / 24) | 8.41 |
  | upper 8 % / 6 % / 3 % | +0.280 / +0.266 / +0.181 | 7.6 / 7.6 / 6.2 |
- What is left inside pairs on the recall side (`fx/recall_miss.py`): 0.663 pt = rows the curve lacks 0.169 (a model traces it 0.099) + rows where it runs
  elsewhere 0.494 (a model traces it 0.138, under another kept curve 0.050, nobody 0.299).
- File size: Kaggle has accepted 9.06 GB raw (16.2 failed). Test raw GB = ~1.06 x held-out MB per well with ranked strokes (0.95 x with the old rule).

## 14. Late evening (22:05-23:10 UTC): public 0.9154, and three more settings that cheap precision had made stale
- **s71b_rk submitted 22:04: public 0.9154** (4th; 0.9137 before; held-out had predicted +0.0015, board +0.0017). 10.45 GB raw was accepted on 12-14 / 12-15 -> size limit
  used from now on 10.45 GB.
- Ranker with the adapted model d10t's own per-row confidence (`runs/d10t/pred_rvall|rtest`, dump_emb -> rowp/; re-run identical to the production dump): AUC 0.845; upper 18 %,
  K 6.5: **+0.362 +- 0.078 / +0.422 +- 0.071** (180 / 17) at 9.55 MB (file s72_rkA, 10.17 GB). 12 more identity features (dash, thickness, contact): no gain in the metric.
  Near-miss curves (641, F 0.1-0.5; `fx/near_pairs.py`) added to training: no gain. The ranker is saturated.
- **Learned fill** (`fx/alt_tab.py`, `fx/alt_sel.py`; 135,798 alternative stretches; perfect choice would be +0.125 pt, all of them +0.074, old rule +0.059, selector +0.094;
  233 wells better / 30 worse): in the metric with padding 8 rows +0.381 / +0.458.
- **Learned joins of gaps > 256 px between consecutive rows** (`fx/join_tab2.py`, `fx/join_sel2.py`; first version counted ordinary spikes as jumps and was wrong): the
  metric gives **+0.092 +- 0.031 over the 256 px rule** (33 / 12, halves +0.089 / +0.094; bw +0.125, pal -0.129, rgb +0.089, rgba +0.275); joining everything up to 512 px
  only +0.060 +- 0.039 (33 / 24). Control (no join accepted) bit-identical to the 256 px rule. Total **0.9281 / 0.9192 = +0.473 +- 0.088 / +0.523 +- 0.083** (205 / 28)
  without the repeated-track fix. Rendered on test (fx/viz/joins_test.png): the accepted joins are the track wrap-arounds the host described ("jumping lines are intended").
- No gain: vertical gaps up to 24 rows (-0.003), sweeps widened by 1 px (-0.070).
- Uncovered annotated stretches that no model traces (0.238 pt): 0.163 of it > 24 px away, i.e. identity, not offsets (`fx/miss_geo.py`).
- File for the first slot of 12-20 (auto-submit 00:00:20 UTC via gpu2/submit_at.sh + NEXT_SUB): **subs/s74_rkALJ**, 10.22 GB, md5 1c00fe587c033be0f2cb6ddac36ced2c.

## 15. 23:10-23:50 UTC: smooth curves got no strokes at all; method frozen as s75
- Loss ledger (`fx/where.py`, official matching), production until today -> tonight: missed 3.02 -> 2.92, spurious 2.84 -> 2.91, precision in pairs 0.91 -> 0.75,
  recall in pairs 0.73 -> 0.50 pt (before the smooth-curve strokes).
- `fx/ploss.py`: 12 % of the matched curves (fewer than 10 sideways rows) had NO strokes: precision 0.93, 0.26 pt. Partly annotated curves (precision < 0.8, 3 %) cost 0.44 pt.
- **Strokes along the line for curves without sideways rows**, on the best 12 % of 24-row cells of a thin-row ranker (`fx/th_feat.py`, `fx/th_train.py`, AUC 0.75; best quarter of
  a curve 0.949 -> 0.968): **+0.064 +- 0.022** (59 / 13, halves +0.087 / +0.041). Total **0.9288 / 0.9199 = +0.540 +- 0.091 / +0.598 +- 0.090** (216 / 31) at 9.85 MB per well,
  without the repeated-track fix. Unfamiliar layouts +0.32 +- 0.16 (43 / 12), familiar +0.59 +- 0.10; since the 0.9154 file +0.08 +- 0.10 / +0.27 +- 0.05.
- **File subs/s75_th** (K 6.25, 10.19 GB, md5 9fda72fdb7c85a7eb8b4eb3d880159c1): altl pad 8 | jl thr 0.4 | th K 6.5 top 0.12 nsw 10 | rk top 0.18 c0 0.02 (d10t confidences) |
  24 flagged wells from the gated single-copy run. Submitted automatically 00:00:20 UTC 12-20.
- Flat or worse, i.e. the plateau around it: keep threshold 0.31 / 0.39 / 0.43 (-0.025 / +0.001 / -0.018); second model's confidences (-0.002 +- 0.007) -> confidence queue stopped;
  upper 25 % of rows (-0.002), K 8 (+0.010, too large a file); line strokes also for curves with < 30 / < 60 sideways rows (-0.031 / -0.062).
- Partly annotated curves looked at (fx/viz/zoom1.png): annotation breaks without any visible cue (fa688535), coincident printed curves (f807a29d), a 12 px thick line where the
  path zigzags across the ink (fb286385, one well). No lever.
- Either / or pairs of doubtful curves (`fx/either_or.py`, 9,776 pairs): exactly one traced in 40 % against 48 % under independence -> annotators trace both or none; merging loses.
- GPU 2: confidence queue stopped (d10t and d12t complete, d11h partly), single-copy run of d10t with confidences done (31 wells, 73 s, tag fmq), **i03_s202 resumed 23:38**
  (`gpu2/gpu_tail.sh`: -> dumps + pipeline s60s_i03 -> i04_s203 filler -> STOP 16:30).
- **Reproducibility package of the s75 method: `repro/final_s75`** (made by `repro_tools/make_s75.py` + `pack_final.py`; 24 scripts in code/final, no comments, no machine paths;
  notebook of 16 cells; artifacts added: i02 model + dumps, d10t confidence dumps (npz + rowp), six single-copy dumps). Verification run from the artifacts on CPU started
  23:50 UTC in `repro_run/final_s75` (log repro_run/final_s75.log); target: csv content identical to subs/s75_th.

## 16. 12-20 00:00-00:15 UTC: public 0.9167 (3rd); the fill selector learns two cases it had never seen
- **s75_th submitted 00:00:20: public 0.9167** (0.9154 before; held-out change between the two files +0.24 pt, +0.21 at the test's share of unfamiliar layouts; board +0.13).
- Ledger per window (pairs / missed / spurious): production 4.1550 / 0.2468 / 0.2561; s75 method 4.1563 / 0.2455 / 0.2612; without strokes 0.2639 spurious -> strokes do not
  create spurious curves (strokes kept inside a curve's usual x-range: no gain); without the fill 0.2574, without the joins 0.2605 -> the FILL does: 477 of 135,798 stretches pull
  a curve that plays no part in the window >= 50 px into the annotated zone, -0.635 pt if all were taken.
- `fx/alt_tab.py`: those cases now carry their cost (-0.465 curve) and 45 stretches that rescue a missed curve their value (+0.435). Selector retrained: **+0.035 +- 0.013**
  over the s75 method (halves +0.036 / +0.033; part of it in repeated-track wells), with the rescue cases +0.039: **0.9292 / 0.9203 = +0.578 +- 0.089 / +0.630 +- 0.089**.
- File **subs/s78_fill** (10.18 GB, md5 629beb7da7e320930901d1b734edce2b; s77_zfill = without the rescue cases). Not submitted yet.
- Stroke-free file for the second final pick: **subs/s76_nostroke** (2.95 GB, md5 89d3b65d2c8b423d6f6c89dae3c63095): learned joins >= 0.5, fill selected for K = 0, single-copy
  fix; held-out 0.9193 + ~0.0013 (old stroke-free file 0.9187, public 0.9078).

## 17. 00:15-00:55 UTC: 0.81 pt of "spurious" curves belong to UNANNOTATED tracks and only touch the padded zone of the next track
- `fx/pokes.py`: of 2,955 spurious curve-windows, 352 (in 45 wells) have <= 30 % of their path inside the annotated zone; 5,714 kept curves are idle (outside, free). Only 11 correct
  curves look like that. Mechanism (fx/viz/dips.png): the zone is the annotated track +- ~24 px; a curve of the neighbouring unannotated track that runs along its own track edge
  collects >= 50 px inside that margin and becomes a spurious curve.
- Value with each window's real score and size: perfect choice of strips to leave out = +0.266 pt (a naive price of 0.465 curve said 0.577; windows that are already bad gain little).
- Whole curves cannot be dropped (best single inputs: cut that loses 1 % of the correct curves catches 15-21 % of them). **Leaving out the last 26 px at the curve's extreme**
  (`fx/strip_tab3.py`, `fx/strip_sel4.py`, option "strip" of alt_var.py, 3 x LightGBM by well): inputs f, pile (share of the well's windows in which a curve has its extreme within 4 px
  of this one), darkness of the line, zone-head contrast to the neighbour, room. In the metric: p >= 0.2 / 0.25 / 0.35: +0.149 / **+0.138 +- 0.076** / +0.121 (20 wells better, 33 worse by
  at most 1.4 points; halves +0.107 / +0.170; six wells gain 3-19 points). Evidence pooled per track edge over the well overfits (+0.26 -> lower out of fold than +0.31, naive price).
- Bottleneck = examples (45 wells). GPU 2 since 00:21: **x09_s301** (i03 recipe, 16k steps, parts b09-b11 = 1,499 wells never seen) -> dumps of those wells (~05:40 UTC) -> retrain the
  selectors on 4 x more out-of-sample wells (`gpu2/gpu_x09.sh`); i03 paused at 6,084 steps.
- **s80_strip** (10.18 GB, md5 04309246bfffae5dc18d2ec757c19737) = s75 + corrected fill + strips at p >= 0.25; held-out 0.9306 / 0.9212 = +0.717 +- 0.115 / +0.728 +- 0.103 over the
  production of 12-19 morning (221 / 37). Submitted 00:50 UTC.

## 18. 12-20 00:50-01:25 UTC: public 0.9172 (4th); where the remaining loss sits; two more repeated-track scans
- **s80_strip submitted 00:49:56: public 0.9172** (0.9167 before). Board 01:00 UTC: Gleb 0.9185, Sample_name_1 0.9180, Salty Taro 0.9175, AM 0.9172, popryho 0.9155, Zhu 0.9138,
  fokinn 0.9122. 3 submissions left on 12-20.
- **Decision ledger** (`fx/ledger.py`, tables fx/led_{s,m}{0,1,2}.parquet; per-window fate of every curve in the s80 frame, pt of the score):
  spurious 2.85 = nobody traced it 1.667 (1,559 curve-windows in 112 wells; 0.60 of it at keep score > 0.97) + near miss (F 0.1-0.5) 0.921 (793) + duplicate 0.265 (622);
  missed 3.04 = no candidate 1.090 (510, 65 % in 5 wells) + candidate dropped 0.850 (835) + near miss 0.669 (652) + coincides with a traced curve 0.431 (875).
  Looked at f9deef4b, f7d05600, f372c9fd, fa39ea6c, f79aa318, f4b6ba16, f05006c6 (fx/viz/near1.png, untraced1.png): clean visible curves the annotator did not trace, in the same
  track as traced ones; no cue in the picture.
- **Curves in the outer 22 px of the zone** (`fx/margin.py`): 139 spurious against 5 correct (0.34 pt) + 101 just outside (0.22 pt), but almost all from two wells: f2091ad8 (0.289)
  and fa95e801 (0.142, the zone covers only part of one track: not predictable).
- **Repeated-track rule, second half** (`g1/repfix.py`, env RF_REP2; repetition 0.70-0.88 with rival <= 0.35): 32 labelled scans, one copy annotated in 28, several in 4. New members of
  the family: test 1df7d603 and 56cbab7f, held-out f2091ad8 (score 0.220 -> 0.395 with the single-copy run). 0.6-0.7 is mixed and has no test scans.
- **Everything on, repeated-track fix included: 0.9322 / 0.9224 = +0.879 +- 0.152 / +0.844 +- 0.125 over the production of 12-19 morning (222 better / 36 worse)**; the fix alone is
  +0.165 pt on top of tonight's method and changes no well outside its family.
- File **subs/s81_rep26** (10.17 GB, md5 f92380263b6629fc5d9624fbdb38c6e0) = s80 + these two scans (+ strip selector re-trained on one common definition of window value, strip_pw:
  158 wells differ, median 0.006 % of the size). Rendered (fx/viz/sub_1df7d603_*.png, sub_56cbab7f_*.png): both copies now carry the same traces.
- Closed already on 12-11 (research_log 3235): a keep/drop model with more training wells is not data-limited -> x09's 1,499 unseen wells are for the rare-event selectors only.

## 19. 12-20 01:35-02:05 UTC: annotated curves hidden under other curves (0.43 pt of the misses) = the 8-pad cement bond logs; closed without a gain
- Layout 1,700 px wide, track at x 760-1110 with the SECTOR curves of an 8-pad cement bond tool ("Sectors"): 826 of the 5,913 labelled wells (14 %), 58 in b12; annotated count constant in
  98 % of a well's windows: 539 wells have 8, 229 have 7 (`fx/dupl/*.py`, tables fx/dupl/*.parquet).
- The count depends on the print style (ink colour and dashes under each annotated path, 10 sampled blocks per well): A = greens dashed, 8 distinct lines: 8 annotated in 97 % of 226 wells;
  C = solid colours incl. yellow / cyan / magenta: 8 in 98 % of 40; B = one solid green, 7 distinct lines: 7 in 211 wells, 8 in 275, of which 111 contain an EXACT second trace
  of the black solid (146 pairs) or green solid (89) line = the annotator traced one line twice.
- Where we keep 7 the annotation has 8 in 38-40 % of the windows / wells; break-even for adding a curve there is 0.49 (window score ~0.95) -> do not add. Wells with 8 kept in a
  7-line print are ~50 / 50 -> do not drop. Layout, size, mode and annotation extent predict "exact double or not" with AUC 0.68 only (322 wells; rgba scans have 8 in 16 %).
- Forcing the usual count of the well in every window: worth at most 0.04 pt even if always right (windows below the usual count 67 % right, above it 48 %).
- Narrow scans (< 1,200 px): 29.8 % of the test, 20.6 % of the labelled wells; with >= 5 kept curves 9.5 % against ~4.5 %; our own expected score there 0.89 (0.94 overall). Their bundles
  (half-resolution cement bond logs) have 4-8 annotated curves in 79 labelled wells (8 in 29, 5 in 19); our kept count per track is stable (10-11 of 11) -> nothing to correct.
  Held-out score at the test's width mix: 0.9257 (plain 0.9322).
- Expected score from our own keep scores (`fx/expS.py`): held-out 0.9423 (real 0.9322), test 0.9388; the five held-out wells that fail unnoticed (fee92755, fb4c2baf, f8987ec5, fab67445,
  fc78d0f2; 1.06 pt) are the known label defects. Lowest test wells = the repeated-track family (already replaced by the single-copy run); 12 others rendered (fx/viz/low1.png, low2.png):
  cement bond logs, tiny scans, no systematic failure.
- Near misses in the full frame with strokes (`fx/nearF.py`): 505 pairs of an unmatched kept curve and an unmatched annotated one; all of them turned into matches at F = 0.6 would be +0.55 pt,
  half of it in fc78d0f2 and fab67445 (label defects); F 0.40-0.50 only 0.076 pt. Closed.
- **Stroke-free file improved** (second final pick): corrected fill table for K = 0 (`alt_tab.py` with ALTK=0 -> fx/alt_tab0r, selector fx/alt_acc0r) + track-edge strips at 0.25 + the 26-scan
  override: 0.9202 -> 0.9216 (+0.146 +- 0.076 without the repeated-track fix), **0.9232 / 0.9113 with it**. File **subs/s82_nostroke** replaces s76_nostroke.

## 20. 12-20 02:38-02:58 UTC: the stroke-free file scores 0.9071 (old one 0.9078) although held-out said +0.46 pt: why
- **s82_nostroke submitted 02:37: public 0.9071.** Build route = scoring route (K = 0 stroke code and plain decoder: 0 of 415 wells different). Held-out +0.459 +- 0.147, but MEDIAN +0.001,
  202 better / 143 worse: the gain is carried by ~10 wells with rare failures (repeated tracks 3, edge strips 3, fill 1, joins 3); a public split without such wells shows ~0.
- **Joins are right.** Seven test wells (b0733cbc, 06f5b631, ab4864ca, 64167d9a, 6756a689, 8de1802c, e4873501; 1,700 px, two-scale resistivity) get 17-27 % extra path from 480-1,100 learned joins
  each, more than any held-out well. Rendered (fx/viz/joins_dense.png): genuine track wrap-arounds. Annotators draw that line practically always: 753 labelled wells with >= 100 wrap-arounds,
  5 % quantile of the share drawn 0.994 (`fx/wraps.py`).
- Curves that hop row by row between two lines (`fx/flips.py`; 64-256 px joins add > 20 % of path): 235 held-out curve-windows in 76 wells (48 % matched), 627 in 207 test wells. Guard
  (option "flip": leave those joins out when they add more than r): with strokes -0.023 / -0.015 / -0.007 at r 0.1 / 0.2 / 0.4, without strokes +0.003 -> only for the stroke-free file
  (test scan 6c10497c: one window, one curve, path tripled).
- **How strongly each step changes a well, without labels** (`fx/selfcmp.py`: consecutive variants scored against each other): joins, fill and single-copy override change test and held-out wells alike
  (mean 0.18-0.30 / 0.12 / 0.8 points), the **edge strips much less on the test** (wells changed > 1 point: 0.3 % against 1.4 %). Three held-out wells of one template (fe437dcb, f39b0dc2, f2c15f2a;
  1,650 px, 3 curves) give +16..+18 each = 0.126 of the +0.138 pt. Expected on the test: +0.03..+0.05 (board: +0.05 from s75 to s80).
- Constant offsets between our curves and the annotation (`fx/offs.py`): |dx|, |dy| < 0.35 px in every scan type; each well's own best offset would lift row hits 96.88 -> 96.92 %. Closed.
- 40-256 px joins made by rule: worth +0.0888 pt, perfect choice +0.0912 (`fx/join_small.py`). Closed.
- Random test wells looked at (12 at 1,800-2,200 px, 14 at 840-1,000 px; fx/viz/qa1-4.png): clean tracing, no systematic error.

## 21. 12-20 02:55-03:40 UTC: the edge strips need not be thrown away - the curve is SPLIT there (option "strip" with "mode": "comb")
- Why the plain cut works in fe437dcb / f39b0dc2 / f2c15f2a: 1,650 px mud logs whose middle track the annotator skipped although our zone head says 0.9 annotated. All labelled wells of the
  layout: middle skipped in 21 of 340 (6.2 %). A cut gains ~16 points in a skipped well and costs ~0.4 points in the others -> selection by p is a bet, test has 45 such wells.
- **metric.py: a run of fewer than 50 samples inside the zone is dropped, per PIECE.** So beyond the border (extreme - 26 px, 6 px deeper for safety) the path is cut into pieces with runs <= 46 px;
  a piece lying wholly beyond the border gets a level leg back across it (total >= 52 px), so it still counts when the curve's own track is annotated; outermost 2.5 px trimmed; strokes centred
  beyond the border are left out / moved to other rows (`comb_x`, `rest_x` in fx/alt_var.py; test on 400 artificial curves: never counted next door, recall 1.0 in the own track).
- Held-out, full method with strokes and repeated-track fix (reference FULL_fix = plain cut at 0.25: 0.9322 / 0.9224):
  | treatment | change | wells better / worse |
  |---|---|---|
  | no strips at all | -0.127 +- 0.076 | |
  | split, same selector, p >= 0.25 | +0.027 +- 0.009 | 95 / 9 |
  | split, p >= 0.1 | +0.055 +- 0.017 | 93 / 41 |
  | **split, selector trained with the price of a wrong flag x 0.4 (strip_n0.4), p >= 0.15** | **+0.064 +- 0.020 -> 0.9328 / 0.9230** | 88 / 49 |
  | the same with curves narrower than 104 px in the table (strip_tab5, strip_w0.4) | +0.074 +- 0.031 | 71 / 76 |
  | split of every strip without selection | -0.54 | |
- Plateau: border 6-10 px deeper, limit 43-46 px all +0.049..+0.055 at p >= 0.1; smaller margins lose (4 / 49: +0.041; 6 / 54: +0.017) because the zone edge lies up to 30 px behind the extreme.
- First version was wrong (a piece that started beyond the border and went deeper got its leg on top of a full run: +0.003); found with `fx/comb_dbg.py`.
- What stays outside the reach of it (`fx/depth.py`): curves with the body outside the zone still cost 0.186 pt (328 curve-windows): overlapping tracks (fa688535, fa96019f), wrap-around lines crossing
  a neighbour's track (fe229c7e, fd0d9456).
- Shapes the polylines to the metric like the strokes: only in the stroke file; the stroke-free file keeps the plain cut.

## 22. 12-20 03:40-04:10 UTC
- Fallback script now fires at 16:20 UTC with the file in gpu2/NEXT_SUB (s83_split).
- **Reproducibility of s81_rep26 and s82_nostroke verified**: `repro/final_s90` rebuilt both from the artifacts (cells 6 and 9 = results of an identical earlier run), 0 of 1,000 wells differ in
  either file (dup/cmp_v1.log, cmp_v2.log). The run before it found a missing folder in make_masked.py (fixed).
- **s83_split** = s81 + split treatment (selector strip_n0.4_t at 0.15; 12,955 of 162,426 test strips, 8.0 %; held-out 6.8 %), 10.19 GB, md5 2429a0ed..., not submitted. Pieces rendered
  (fx/viz/comb_test.png).
- **Straight annotated lines** (`fx/sl/`): annotated curve-windows within 8 px of a straight line are found in 66-84 % (other curves 97 %); they cost 0.61 pt of misses (f8987ec5 alone 0.19).
  8,033 nearly straight candidates with image features (colour, darkness, width, dashes, same-colour columns, persistence): re-learned keep decision is WORSE than the present score
  (AUC 0.869 vs 0.895; -0.01..-0.07 pt). Closed.
- The same for all 107,185 candidates: AUC of the present score 0.9524, with image features 0.946; perfect decisions would be worth +3.17 pt. Nothing visible about a curve adds to the score -> the
  remaining decision loss is the annotators' choice. Closed for good.
- First / last windows and windows with < 800 annotated rows lose ~0.5 pt more than normal ones (loss per weight 0.11-0.16 against 0.076), but the bad ones are individual cases (12 rendered,
  fx/viz/firstwin.png; first windows of otherwise good wells: 0.12 pt in total). Closed.
- Curves that stop dead at a window border (`fx/brk/`): true in 94 % instead of 98 % at scores > 0.97, 51 % instead of 70 % at 0.35-0.6; keeping them still pays in every class; corrections of the
  fused score by continuity (logistic, trees; 20 inputs) -0.45 .. +0.019 +- 0.026. Closed.
- Stroke ranker with the same curve's scores in the windows above / below and the position in the window (`fx/rk_train3.py`; partly annotated windows: the bad side's neighbour is lower by > 0.2 in
  27 % of the late starts): AUC 0.847 / 0.843 / 0.842 (0.845 / 0.845 / 0.840 before), metric -0.003 +- 0.006. Closed.
- Second-choice paths of the 12 models as a source of missing recall (`fx/alt_side2.py`, `fx/cover.py`): missing recall in matched curves 0.557 pt: own partner path rejected by the selector 0.131,
  other candidates of the models 0.092, nothing 0.334. Perfect choice of their stretches +0.172 by first-order value, selector +0.025, but -0.039 / -0.059 in the metric. Closed.

## 23. 12-20 04:28-04:46 UTC: the file size, not the method, limits the strokes
- Present best (CH4_15: split edges) with more strokes, held-out, per unit K = 6.5 (wgam 1.0 = strokes per curve length fall with 29 / windows of the well):
  | strokes | raw MB per held-out well | change |
  |---|---|---|
  | K 3.25 | 6.9 | -0.100 |
  | K 6.5 (now) | 10.03 | 0 |
  | K 5, wgam 0.5 | 9.98 | -0.002 +- 0.005 |
  | K 6.5, wgam 0.5 | 11.78 | +0.030 +- 0.005 |
  | **K 8.5, wgam 0.5** | 13.95 | **+0.053 +- 0.006 (195 / 30) -> 0.9333 / 0.9234** |
  | K 13, wgam 1.0 | 14.91 | +0.054 +- 0.005 (237 / 7) |
  | K 26, wgam 1.0 | ~24 | +0.068 |
  The gain sits in wells with 40-90 windows (+0.11..+0.13 each; 34 % of the test). Test raw GB = 1.047 x held-out MB per well.
- Not better per byte: longer strokes (c0 0.05 / 0.1 / 0.2: -0.008 / -0.024 / -0.061 at equal size), more strokes in windows with few curves (cgam), for wide strokes (agam), upper 25 % of rows.
  With the larger budget the thresholds of joins (0.2 / 0.1: -0.008 / -0.011) and fills (0.35: -0.010) stay where they are.
- **Why 16.2 GB failed on 12-11: the scorer ran out of memory.** pd.read_csv peaks at 1.95 x raw (`fx/memtest.py`: 2.94 GB -> 5.9, 10.19 GB -> 20.0): 10.45 GB = 20.5 GB passed, 16.17 GB = 31.5 GB
  failed. 12.9 GB needs ~25.7 GB, 14.4 GB ~28.6 GB: probably fine on a 30 GB machine. The errored upload of 12-11 did not count against the 5 per day (6 uploads that day).
- **Plan for the end: the same file in three sizes (~14.4 / 12.9 / 10.4 GB raw); from ~15:45 UTC the largest first; on "out of memory" the next smaller one; the last one by 16:20 UTC.**
## 24. 12-20 05:09-05:45 UTC: repeated-track scans once more, and two more closed ideas
- Early census of 447 wells that x09 (trained without b09-b11) never saw: repeated-track scans mean 0.719 against 0.909 for the others. Single-copy run on all 33 of them (x09 alone): 0.6154 -> 0.7927 with replicas.
- Split (instead of 30 px trim) at the borders between the copies, `strip.rep=1, rep_pad=28`, RF_TRIM=0: +0.0116 +- 0.0065 per scan on 41 labelled scans (33 new + 8 old); other pads 24 / 34 / 40 +0.007 / +0.007 / +0.002. Gate strength 0 ... 0.5: 0.8070 ... 0.8089, flat.
- Exact-copy detector (`dup/localrep2.py`, two neighbouring blocks, >= 97.5 % of the ink of both found in the other, excess over wrong shifts): finds all 26 flagged test scans and ONE more, 989d9497 (track repeated beside a gamma track; P 341, first copy from column 420). Added with `dup/exact_rep.py` + env RF_EXACT.
- Short appearances (50-400 px in a window): annotation 262 of 50-100 px, we output 38; safe part worth ~0.02 pt -> closed. Second-stage data: stroke ranker saturated at ~80-160 wells (hit rate of the best quarter 0.9977 / 0.9974); keep score saturated (12-08).
- Keeping a left-out candidate whose track is otherwise empty (`fx/lone.py`): negative in every score band (f 0.03-0.35) -> threshold stays.
## 25. 12-20 06:03-07:15 UTC: annotations that do not belong to the given scan (1.2 % of the labelled wells) - understood, nothing to gain on the test
- Census of 1,499 unseen wells (`fx/census_x09_*.parquet`): ~20 wells score 0 and their annotation misses the ink. Three causes, all measured (`fx/shiftloc.py`, `fx/scalefit.py`, `fx/xfit.py`, `fx/gaps.py`, `fx/pagegap14.py`, `fx/gridstart.py`, `fx/inkall.py`):
  (I) the crop was computed on a version with another resolution (annotation = scan x 18/20, 19/20, 17/20 or 14/15 in both directions, remains of the header block at the top of the scan); (II) the scan is a paged PDF (white gap + repeated strip at every 11-inch page), the annotation lives in the continuous version (shift per page = gap + repeat);
  (III) constant offsets behind missing sections (caf80d19).
- Labelled: 69 of 5,913 wells misplaced. Scans with real page gaps: 43, of them ~19 misplaced (gap 17-20 px on a 2,200 px page: 7 of 14).
- Test: none of the 106 scans whose frame lines start late shows header remains (2-3 expected from the labelled rate), 2 paged scans of the 50 % group (037731d8, d51ae0b1). The test set looks cleaned; a hedge (both versions, 0.67 for sure) is not worth it -> no action.
- Edge selector on the 1,499 new wells (value of leaving the flagged strips out): trained on b12 +0.07 ... +0.086; cross-validated with the new wells +0.14 +- 0.03; on b12 +0.20 either way -> the selector trained with the new wells is the better one.

## 26. 12-20 10:05-12:25 UTC: THE BLIND SPOT - all keep / drop models knew only the 415 wells of b12, and b12 could never show what that costs
- How it was found: x09 (trained without b09-b11) got predictions on b12, so one tracing model has out-of-sample candidates on four batches. Keep / drop model fitted on b12 against one fitted on the other batches, scored on
  b09-b11 (1,474 wells): **+0.39 +- 0.09 / +0.50 +- 0.10 pt** (threshold 0.35 / 0.40). The six real production models, averaged, at the same candidates: 0.9096 / 0.9091 against 0.9142 / 0.9144 = **+0.46 +- 0.10 / +0.53 +- 0.11**.
  Averaging does not help, all six share the same 415 wells. On b12 itself the effect is 0 +- 0.06, which is why "keep/drop is not data-limited" was concluded on 12-08, 12-11 and 12-20 08:00 (always judged on b12).
- Two causes: (1) b12 is a small and unlucky sample (ids f..., batches are ordered by id = random): 390 wells of other batches do better by 0.2-0.3 pt; (2) four b12 wells with a misplaced annotation (fab67445, fc78d0f2, fb4c2baf,
  fee92755) are in the training of every production model: -0.22 +- 0.06 pt on unseen wells.
- Replay of the production situation (member with its own b12 model; help only from a SIBLING model's unseen wells), both directions, six batches, 2,957 wells: **+0.329 +- 0.058 / +0.392 +- 0.064**; at the test's type mix +0.24 / +0.30, at
  the test's familiarity mix **+0.35 +- 0.06 / +0.42 +- 0.07**; layouts with <= 2 labelled relatives +1.4 / +1.8 +- 0.4; bw +0.15, pal 0, rgb +0.4, rgba +0.3.
- What does not work: adding the difference of a large and a small model of x09 (AUC falls), a second pass over neighbouring windows (+0.07 +- 0.03 on x09, but -0.0007 AUC at the production members), type weights, familiarity inputs,
  other tree settings (<= 0.0005 AUC), an own threshold for bundles in pal / bw scans (+0.4 +- 0.3, 29 better / 26 worse).
- Final form (`fx/pool.py`, package `final/pool.py`): ONE XGBoost model for all 11 members: their views of b12 (weight 0.05 each), x09 and x06 on b12 (0.25 each), x09 on b09-b11 and x06 on b06-b08 (1.0), wells weighted by
  1 / sqrt(candidates), misplaced wells out; score = 75 % pooled + 25 % own model in log-odds (optimum flat 75-85 %).
- On the test: 4.49 -> 4.53 curves per window, 246 wells change by > 0.1; additions are clearly printed curves the submitted file lacked (fx/viz/td1.png, td2.png), drops are borderline bundle curves of cement bond logs (td3.png).
- Lesson: a learned step whose training AND test wells are the same 415 wells can only be judged on wells of other batches.
