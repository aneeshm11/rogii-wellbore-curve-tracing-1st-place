# 2. Walkthrough of the final method

The final file (`s96_pool`, 0.9204 public, **0.9283 private**) is produced by the package in [`solution/`](../solution). This page follows the notebook step by step. In brackets: the measured value of a step on the 415 held-out wells, in points (1 point = 0.01).

```mermaid
flowchart TD
    A[6,913 scans] --> B[Image store + annotation tables]
    B --> C1[5 tracing models<br/>1-bit scans]
    B --> C2[6 test-adapted tracing models<br/>colour, palette, gray scans]
    B --> C3[3 helper models<br/>never saw some batches]
    B --> C4[1 independent model<br/>source of paths]
    C1 --> D[Bundles traced one ink colour at a time]
    C2 --> D
    D --> E[Candidate tables, 98 features]
    C3 --> F[One pooled keep/drop model<br/>~4,000 labelled wells]
    E --> F
    F --> G[Late fusion per scan type]
    G --> H[Scans that repeat a track:<br/>predicted on one copy]
    G --> I[Learned fill, joins, track edges]
    C4 --> I
    H --> J[Row ranking and strokes]
    I --> J
    J --> K[submission.csv.zip, 14.2 GB raw]
```

## Step 1. Preparation

`code/prep/parse_ann.py` turns the annotation CSVs into tables, `build_store.py` stores every scan in chunks of 256 rows (zstd, about 60 times smaller than raw RGB; a random crop costs 12 ms), `agree.py` measures how well each annotation lies on the ink. 23 training wells below 50 % agreement are never trained on.

## Step 2. The tracing model ("CurveFormer")

**Why not a pixel map?** A segmentation mask cannot hold two curves on the same pixels and says nothing about identity. The model therefore predicts a *set of curves*, each with its own mask.

- **Backbone:** ConvNeXt-Small (`convnext_small.in12k_ft_in1k`), 60.4 million parameters in total, plus a full-resolution stem for thin strokes.
- **Neck and decoder:** FPN with a two-layer transformer encoder, then a six-layer decoder with 48 learned queries and masked cross-attention. Every query outputs a mask at stride 2.
- **Heads:** is this an annotated curve; how well does the mask match (quality); where did annotators work (zone); where do curves end.
- **Loss:** Hungarian matching on classification, balanced BCE, Dice and a **row-wise term**: in every pixel row the softmax over x must put its mass on the annotated interval. Mask and "no object" terms only act inside the annotated zone. This way curves that were deliberately not traced become negatives, and nothing is claimed about unlabelled tracks.
- **Input:** full-width crops of 1,024 rows. Wells are drawn uniformly, re-weighted 70 % of the way to the test set's scan types. Augmentation: flips, colour permutation, gamma, 1-bit and gray rendering, scale 0.85 to 1.2.
- **Training:** AdamW, learning rate 2e-4 (backbone half of it), cosine schedule, EMA 0.999, bf16, about 70 GB of GPU memory.

At inference a window of 1,600 rows plus 32 rows of context on each side goes through once. The masks are reduced to one x-interval per row; everything after that runs on the CPU.

**Lineage.** The final models stand at the end of a chain of runs, listed with parents, steps and seeds in [all training runs](tables/models.md) and in `solution/code/configs/lineage.json`:

```mermaid
flowchart LR
    I[ImageNet] --> A[a01r<br/>5.5k steps] --> C1[c01_r3<br/>24k] --> C3[c03_long<br/>22k]
    C3 --> C4[c04_st] --> D10[d10_cst<br/>15k] --> D12[d12_cst<br/>13k]
    C3 --> C5[c05_st] --> G31[g31_cst<br/>13k]
    C3 --> C10[c10_long<br/>24k] --> C11[c11_st] --> D11[d11_cst<br/>13k]
    C10 --> C12[c12_long<br/>10k] --> E22[e22_cst<br/>13k]
    D10 --> R51[r51_rib] --> R53[r53_ribc]
    D10 --> D10T[d10t, d10x<br/>8k each]
    D11 --> D11H[d11h]
    D12 --> D12T[d12t]
    G31 --> G31T[g31t]
    E22 --> E22T[e22t]
```

## Step 3. Learning from machine labels

Self-training on the test images is explicitly allowed by the competition rules. Labels come only from our own models: curves with a fused score of at least 0.6 are kept, tracks in which a doubtful curve (0.2 to 0.6) runs are cut out of the supervised zone for that window ("carved" labels). 1,409 wells carry such labels: 994 test wells and the 415 held-out wells, the latter with out-of-fold scores.

What mattered was the **dose** [+0.40 for one model]:

| Self-training | Result |
|---|---|
| 2,400 to 8,000 steps | small and noisy |
| **13,000 to 15,000 steps** (`d10`, `d11`, `d12`, `e22`, `g31`) | the first real step after days |
| + 8,000 steps with test images drawn twice as often (`d10t`, `d10x`, `d11h`, `d12t`, `g31t`, `e22t`) | gains on colour and palette scans, **costs on 1-bit scans** |
| a second such round, or aiming at unfamiliar layouts | worse on every board |

Hence the final file uses the adapted models only for colour, palette and gray scans, and the five earlier ones for 1-bit scans.

## Step 4. Bundles, one ink colour at a time

Cement bond logs show 8 to 11 strands one or two pixels apart. A specialist model works on crops around such bundles, stretched three times sideways. In regions drawn in a few exact colours, it sees **one ink colour at a time**, so strands that cross become isolated lines. Its lines are then *transplanted*: a candidate of the base model keeps its scores and only takes over the better geometry [+0.2]. Replacing the candidates instead of transplanting lost most of the gain, because it confused the next step.

## Step 5. Which curves did the annotator trace?

This is the largest source of loss. Every candidate gets 98 features: scores, geometry, rank in the window, relation to stronger candidates, evidence from the same curve in neighbouring windows (chains), tracks and how many curves they usually hold, ink colour, zone.

Until the last day every model had its own LightGBM classifier, trained on the 415 held-out wells, because these were the only wells the tracing models had not seen. On 20 December a helper model that had never seen three further batches showed what this costs: **0.3 to 0.5 points on every other batch** - invisible on the held-out batch itself.

The final file therefore uses **one pooled XGBoost model** (`code/final/pool.py`):

- three helper models, each trained without some batches, provide candidates on **3,566 labelled wells they never saw** (`x09`: batches 9-11, `x06`: 6-8, `x03`: 568 wells of 1-5, mostly 1-bit, palette and rare layouts);
- plus the candidates of all eleven production models on the held-out wells, with a small weight;
- 69 labelled wells whose annotation does not lie on the scan are left out;
- final score = 85 % pooled + 15 % own classifier, averaged in log-odds.

Measured on 2,957 wells that no part of the replay had seen: **+0.33 +- 0.06**, for layouts with at most two labelled relatives +1.4 +- 0.4.

## Step 6. Fusion

Candidates of the models are clustered; the score is the weighted mean of the models' scores (absent = 0); the path comes from the first model. Curves with a score of at least 0.35 are kept. A window that would stay empty gets its best candidate, because an empty window can only score zero.

## Step 7. Scans that show the same track twice

27 test scans print one track two or more times side by side. The models jump between the copies, and annotators traced one copy, usually the first. Two detectors find these scans (repetition of the ink across the width; exact copies of neighbouring blocks). The six models then run on a version of the image in which **only the first copy is visible**, a gate compares the result with the normal run, and the curves are written into every copy [+0.13 to +0.17].

## Step 8. Learned corrections

Four small models decide things that a fixed rule had decided before. They look at the paths of twelve models and at the ink:

| Decision | Value |
|---|---|
| **Fill:** which stretches that only other models traced are added to a curve | +0.09 |
| **Joins:** which sideways jumps of more than 256 px are drawn (a curve that leaves its track and re-enters on the other side is *one* curve, as the organisers confirmed) | +0.09 |
| **Track edges:** a curve of a track that was not annotated often touches the zone of the next track and counts as an error there. It is split into pieces whose part beyond the border stays below the 50 px that the metric counts | +0.2 |
| **Rows for strokes:** see step 9 | |

## Step 9. Strokes on reliable rows

Precision is measured on the points of the submitted polyline, and points may repeat. On rows that are certain to lie on the annotated curve, the path is therefore drawn back and forth with short strokes, about 8.4 times the length of the curve in total. The share of correct points of the pair rises, although nothing else changes.

It only works if the chosen rows are right. A ranker (43 features: agreement of twelve models, row confidence of the network, ink, shape) picks the best 18 % of the rows with sideways movement; of these, more than 99.7 % hit the annotation. Smooth curves get strokes along the line on their best 12 % of cells. Short wells get relatively more strokes, because every well counts the same.

| Version | Held-out | Public | Private |
|---|---|---|---|
| Same models without strokes (file 40) | 0.9187 | 0.9078 | 0.9138 |
| First, rule-based strokes (file 39) | 0.9234 | 0.9128 | 0.9182 |
| Current method with the standard decoder (file 48) | 0.9232 | 0.9071 | 0.9160 |
| Ranked strokes and split edges (file 49) | 0.9334 | 0.9192 | 0.9265 |

The stroke budget is limited by the scorer's memory: `pd.read_csv` needs twice the raw size. 14.2 GB passed, 16.2 GB did not.

## Step 10. Checks before the upload

All 1,000 ids in order, the official parser on every well, limits (300 curves, 5 million points per well), size, and a comparison of every well with the previous file. This comparison caught a missing setting in the last build, half an hour before the upload.
