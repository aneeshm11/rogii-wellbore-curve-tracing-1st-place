# 4. Catalogue of experiments

Every experiment we ran, grouped by question. Values are points (0.01) on the 415 held-out wells with the official metric, written as *plain / re-weighted* where both exist; "+-" is the standard error of the paired difference. "Oracle" means that labels were used to find the most an idea could bring; it is never a forecast. Dates point to the [journal](../journal), where the scripts and all variants are listed.

**Contents:** [Model and training](#a-model-and-training) · [Self-training](#b-self-training) · [Decoder and geometry](#c-decoder-and-geometry) · [Bundles](#d-bundles) · [Keep or drop](#e-keep-or-drop) · [Fusion](#f-fusion) · [Strokes](#g-strokes-and-file-size) · [Fill, joins, edges](#h-fill-joins-and-track-edges) · [Repeated tracks](#i-scans-with-repeated-tracks) · [Data and annotation](#j-data-and-annotation) · [Where the loss sits](#k-where-the-loss-sits)

## A. Model and training

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | Which representation loses nothing? | one x-interval per row at stride 2: 0.9996; stride 4: 0.9995 | masks at stride 2 |
| 4 Dec | Crops of 1,024 rows or full windows (1,664)? | 0.775 against 0.757 at 2,000 steps | 1,024 |
| 4 Dec | Coincident curves as one target with a count? | the count works, but separate targets do better exactly on coincident curves (0.867 against 0.831) | every curve its own target |
| 4 Dec | Does the first stage overfit? | loss and AUC on training and held-out wells are equal | train longer |
| 4 Dec | 12,000 -> 29,500 -> 51,500 steps | 0.8777 -> 0.8926 -> 0.8932 | saturates after about 30,000 |
| 4 Dec | Head for curve ends, used to cut curves | -1.6 to 0.0 at every threshold | head stays, cutting does not |
| 6 Dec | Without flips and colour permutation | 0.8929 against 0.8932 | augmentation is not the problem |
| 6 Dec | Half of the wells, 9,000 more steps | class loss stays at 0.46 (all wells: 0.416) | **labelled wells are the limit** |
| 6 Dec | Larger, independent backbone (ConvNeXt-B, 36,000 steps) | 0.8982 / 0.8869, unfamiliar layouts -2.2 +- 1.0 | rejected |
| 6 Dec | Mask-piloted queries | -0.14 +- 0.13 | neutral |
| 6 Dec | Scale 0.45-1.25; doubling the size of small scans | +0.14 +- 0.17; -0.05 | low-resolution scans are other log types, not smaller ones |
| 6 Dec | More 1-bit and gray rendering | unfamiliar +1.2 +- 0.5 raw, gone after the second stage | rejected |
| 6 Dec | Include the held-out batch in training | public +0.01 | rejected, the batch stays unseen |
| 7 Dec | A third supervised cycle (24,000 steps) | +0.11 +- 0.15 | stop supervised cycles |
| 11 Dec | Independent ConvNeXt-S | 0.9041 / 0.8932 alone, 0.00 in the fusion | not a fusion member |
| 11 Dec | How noisy is a training run? | same recipe, two seeds: **0.65 +- 0.16** apart on 925 unseen-layout wells | compare chains, never single runs |
| 11-12 Dec | Seven recipe arms on the unseen-layout ruler (rendering, dashes, class boost, unseen images) | all inside the seed noise | none adopted |
| 19 Dec | Independent model with pseudo-labels (`i02_s201`) | +0.005 in the fusion | used only as a source of paths |

## B. Self-training

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | 8,000 steps with 957 machine-labelled wells | raw +0.7 to +1.0, full pipeline 0.0 | as a merge partner only |
| 4-6 Dec | Second and third generation, 2,400-3,000 steps | +0.11 +- 0.16 | "exhausted" - **wrong, the dose was too small** |
| 7 Dec | 15,000 steps (`d10_cst`) | **+0.40 +- 0.16**, public +0.27; hard wells gain even when they were not among the labels | the recipe of all later models |
| 7 Dec | Same recipe, other parent (`d11`); second round (`d12`) | +0.45; -0.02 | reproducible, but only once |
| 8 Dec | Labels of the fused pipeline; hard wells included ("carved" labels) | 0.9141 / 0.9023; +0.02 +- 0.11 | carved labels kept: public +0.05 |
| 12 Dec | 8,000 steps with test images drawn twice, all five members | 1-bit scans -1.2, palette +0.3, RGB 0 | adapted models for everything but 1-bit |
| 13 Dec | Second round | held-out -0.28 / -0.39, public -0.17 | dropped |
| 14 Dec | Five replicates with new seeds | 0.9119 public against 0.9118 | the effect is real |
| 14 Dec | Aimed at unfamiliar layouts (drawn 4x) | -0.22 on familiar wells, public -0.29 | dropped |
| 14 Dec | Half the dose | best held-out fusion (0.9198 / 0.9070), public -0.07, private +0.19 | not used, in hindsight equal or better |
| 14 Dec | 10 to 15 members | 0.9172-0.9179 | no gain from more members |

## C. Decoder and geometry

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | Cut a curve where consecutive rows are more than 64 px apart | **+2.7** | adopted |
| 6 Dec | Sweep runs two cells wide too | +0.13 +- 0.02 | adopted |
| 6 Dec | Single-pass decoders for thick strokes | -0.3 and -2.0 | rejected |
| 7 Dec | Registration: shift (-0.5, +0.4) px, one decimal | **+0.21 / +0.23** | adopted |
| 7 Dec | Every other decoder parameter, mask thresholds, padding, per-stretch shifts, jitter | within 0.05 | the decoder is at its optimum |
| 7 Dec | Best decoding per curve chosen by the label (oracle) | +0.15 / +0.19 | closed |
| 4-7 Dec | Consensus geometry of several models | +0.05 | the deviations are shared by all models |
| 7 Dec | Section seams: a detector with AUC 0.99 | oracle +0.10 / +0.14 in a controlled comparison | too small, closed |
| 7 Dec | Printed or blank bands as cutting rule | -0.6 to -3.7 | rejected |
| 8 Dec | Trim stretches inside a neighbouring track | -0.05 to -0.76, even with the true zones | rejected |
| 19 Dec | Constant offsets per well or scan type | < 0.35 px everywhere | closed |

## D. Bundles

| Date | Question | Result | Decision |
|---|---|---|---|
| 6 Dec | How much loss is swapped identity inside bundles? | 1.1 points inside pairs | a target for a specialist |
| 6 Dec | Repairs by colour, order or thinning after the model | -12 to +0.6 per window | rejected |
| 8 Dec | Existing model on a stretched crop | F per strand 0.82-0.87 against 0.91 | must be trained |
| 8 Dec | Trained specialist (`r51_rib`) | +0.14 / +0.16, public +0.04 | adopted |
| 8 Dec | One ink colour at a time (`r53_ribc`) | F of strands 0.944 -> 0.965, but 0.0 in the pipeline when the candidates are replaced | see next line |
| 8 Dec | **Transplant only the geometry** | **+0.21 +- 0.05**, public +0.12 | adopted |
| 8 Dec | Colour tracing for ordinary pairs of curves | +0.01 | no colour model for whole pages |
| 20 Dec | Eight-pad bond logs: do they always show eight curves? | 7 or 8 depending on print style, exact doubles in 40 % | rule would be a coin toss, closed |

## E. Keep or drop

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | Second stage with gradient-boosted trees | +1.1 (public +0.6) | adopted |
| 4 Dec | Track counts, chains, zone profile, cover | +0.2 to +0.4 | adopted |
| 4 Dec | Candidates below a class score of 0.05 | -0.2 | rejected |
| 4 Dec | Training wells of the tracer as extra data | +0.5 for the first model, -0.1 later | in-sample bias |
| 6 Dec | Expected-score maximisation instead of a threshold | -0.04 +- 0.04 | the threshold is optimal |
| 6 Dec | Learned stacker on top of the fusion | -0.5 | fusion stays a fixed rule |
| 7 Dec | Query embeddings | AUC 0.9783 -> 0.9784 | nothing; confirmed on 20 Dec with 4x the data |
| 7-8 Dec | Layout familiarity, zones of similar wells, annotation density | 0.00 | closed |
| 8 Dec | Printed curve names (OCR of all 415 wells) | 0.00 +- 0.06; 8.5 % of the curves carry a name | closed |
| 8 Dec | File metadata as features | -0.01 +- 0.03 | closed |
| 8 Dec | Bagging, chain extremes, colour partners | -0.02 to +0.07 | closed |
| 10 Dec | Do annotators follow conventions per layout? | agreement barely above chance (kappa 0.07-0.33) | no, every well has its own needs |
| 20 Dec | **Trained on other batches instead of the held-out one, judged on other batches** | **+0.39 +- 0.09 / +0.50 +- 0.10** | the blind spot |
| 20 Dec | Replay with a sibling model's unseen wells, 2,957 wells | **+0.33 +- 0.06** (rare layouts +1.4 +- 0.4) | pooled model, final file |
| 20 Dec | + 568 test-like wells of a third helper | +0.14 +- 0.06 at the test's mix | adopted |
| 20 Dec | + 332 ordinary wells | 0.00 | the curve is flat for common layouts |
| 20 Dec | Transformer over all candidates of a well | AUC 0.973 against 0.978; as a correction 0.9767 against 0.9768 | the whole page adds nothing |
| 20 Dec | Second pass over neighbouring windows; thresholds per scan type | +0.07 on one model, -0.0007 AUC on the others; 0.00 | rejected |

## F. Fusion

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | Merge a clearly weaker model | -0.3 | only equally strong members |
| 7 Dec | Late fusion of three long self-trained models | +0.07 / +0.14, public **+0.32** | adopted |
| 8 Dec | Four, five, six members | +0.01, public 0.00 | saturated |
| 10 Dec | 21 other fusion rules | none better; "present members only" -0.32 | absent members count 0 |
| 12 Dec | Choose the fusion per scan type | public +0.15 against one fusion for all | adopted |

## G. Strokes and file size

| Date | Question | Result | Decision |
|---|---|---|---|
| 6 Dec | Repeat steep stretches | 0.00 | "no gain" - before the registration fix, and the wrong rows |
| 10 Dec | Repeat the centres of sideways stretches four times | **+0.36 / +0.45** (207 better, 16 worse) | the strongest single idea |
| 11 Dec | Bytes per gain: stroke width, rows, dots | 6.2 GB for +0.29 / +0.35 | the scorer's memory is the limit |
| 11 Dec | More strokes in short wells | +0.03 / +0.06 | adopted |
| 11 Dec | First learned allocation | below the rule at every size | rejected - it had learned the curve, not the row |
| 11 Dec | Strokes along straight stretches | -0.11 to -0.16 | rejected |
| 19 Dec | Only where twelve models agree | +0.065 +- 0.013 | adopted |
| 19 Dec | **Ranker for rows** | +0.32 / +0.36 over the rule, with fill | adopted |
| 19 Dec | + row confidence of the network | +0.05 / +0.07 | adopted |
| 19 Dec | Smooth curves on their best 12 % of cells | +0.064 +- 0.022 | adopted |
| 20 Dec | Budget 6.5 -> 8.5, softer weight for short wells | +0.053 +- 0.006 | adopted |
| 20 Dec | Where is the memory limit? | `read_csv` needs 1.95x the raw size: 14.2 GB passes, 16.2 GB does not | 14.2 GB |
| 20 Dec | Strokes concentrated in one part of the window; wider or longer strokes | -0.02 to +0.02; -0.01 to -0.19 | rejected |

## H. Fill, joins and track edges

| Date | Question | Result | Decision |
|---|---|---|---|
| 4 Dec | Joins at wrap-arounds by rule | 1.8 % of the jumps are joined in the annotation; all joins -1.2 | rejected without strokes |
| 11 Dec | With strokes: joins up to 256 / 512 / 1,000 px | +0.05 / +0.13 / hurts unfamiliar layouts | 256, later learned |
| 19 Dec | Stretches that at least four of twelve models trace | +0.108 | adopted |
| 19 Dec | Learned fill and learned joins > 256 px | +0.094 of 0.125 possible; +0.092 +- 0.031 | adopted |
| 20 Dec | Curves of unannotated tracks that touch the next zone | 0.81 points of "spurious" curves; leaving the edge out: +0.138 +- 0.076 | adopted |
| 20 Dec | Split the edge instead of leaving it out | +0.064 +- 0.020 more | adopted |
| 20 Dec | Selector trained with 1,499 unseen wells | +0.176 +- 0.034 on them (before: +0.053) | adopted |

## I. Scans with repeated tracks

| Date | Question | Result | Decision |
|---|---|---|---|
| 19 Dec | How common are they? | 81 of 5,913 labelled and 24 test scans; the first copy is annotated in 60 % | predictable only in part |
| 19 Dec | Repair by folding and copying | +0.075, public -0.02, private +0.09 | not adopted at the time |
| 19 Dec | **Predict on an image with one copy**, copy the result | +0.134 | adopted |
| 19 Dec | Gate against thin reference lines | keeps +0.12, avoids false curves on the test | adopted |
| 20 Dec | Split at the borders between copies; detector for exact copies | +0.012 per scan; three more scans | adopted |

## J. Data and annotation

| Date | Question | Result |
|---|---|---|
| 4 Dec | Do annotations lie on the ink? | median 99.9 %; 0.4 % of the wells below 50 % |
| 6-7 Dec | Why do some wells score zero? | shifted crops, paged PDFs with repeated strips, rotated scans |
| 10 Dec | Is there any leak between training and test? | none: no duplicates, no hidden metadata, ids are hashes |
| 10 Dec | How well do two annotators agree? | twelve scans annotated twice: 0.946 on average |
| 20 Dec | Which wells are misplaced, exactly? | 69 of 5,913, three causes measured; the test set looks cleaned |

## K. Where the loss sits

Ladder of the best single model on 7 December (labels used, *not* forecasts):

| Repair | Plain | Re-weighted |
|---|---|---|
| all keep/drop decisions right | +3.43 | +3.81 |
| all matched curves traced perfectly | +2.49 | +2.70 |
| both | +6.25 | +6.89 |
| + a candidate for every annotated curve | to 0.9986 | to 0.9979 |

Final method on 20 December: spurious 2.85 points (nobody traced it 1.67, near misses 0.92, duplicates 0.27), missed 3.04 points (no candidate 1.09, dropped 0.85, near misses 0.67, coincident 0.43), tracing inside pairs 1.28 points.
