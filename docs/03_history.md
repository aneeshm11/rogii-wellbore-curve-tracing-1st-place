# 3. How the solution came about

Seventeen days, 50 submissions, told in phases. Every phase ends with the decision that led to the next one. Numbers without a label are public scores; all three scores of every file are in [the submission table](tables/submissions.md), and the unabridged notes in the [journal](../journal).

```mermaid
timeline
    title Best public score over time (private score of the same file)
    4 Dec : 0.8718 first model : 0.8957 after five files (0.9068)
    6 Dec : 0.8970 forensics (0.9069)
    7 Dec : 0.8990 registration bug : 0.9017 long self-training : 0.9049 fusion (0.9139)
    8 Dec : 0.9070 bundles (0.9147)
    11 Dec : 0.9113 strokes (0.9182)
    14 Dec : 0.9128 test adaptation (0.9182)
    19 Dec : 0.9154 ranked strokes (0.9227)
    20 Dec : 0.9192 split edges (0.9265) : 0.9204 pooled decisions (0.9283)
```

## Phase 1 - Understand first, then train (4 December)

The first hours went into the data and the metric, without a GPU. Oracles on the true annotation showed that pixel accuracy is almost free, and that *instances* decide the score: how many curves, which ones, and that several can share the same pixels. **Decision:** no pixel map with skeletons (the public baseline scores 0.42 that way) but a set-prediction network with one mask per curve.

The first model scored 0.77 on 40 validation wells after 2,000 steps, and after a fix in the decoder (cut a curve where two consecutive rows do not touch: +2.7 points) the largest loss was already visible: **which curves to keep**. A second stage, gradient-boosted trees on candidate features, brought +1.0. Two submissions of the same predictions, with and without it, confirmed both the local metric and the second stage: 0.8718 and 0.8779, predicted 0.8711 and 0.8777.

Longer training was the lever of the day (0.8913), then merging two equally strong models (0.8952, 0.8957).

*Rejected on day 1:* mirrored test-time views, merging coincident curves into one target with a count, taller crops, cutting curves at predicted end points, rules for lone candidates, training wells as extra data for the second stage (once the model is well trained it recognises them, and its scores there are too good to learn from).

## Phase 2 - Forensics (6 and 7 December)

We were 12th, and more training no longer helped. Instead of the next experiment, we took the loss apart well by well.

| Finding | Consequence |
|---|---|
| Half of the loss sits in 12 % of the wells; five wells score zero, most of them because their annotation does not lie on the published scan | about 1.3 points are out of reach for everyone |
| Trained on half of the wells, the decisions do not improve with more steps | labelled wells, not steps, are the limit - a finding that returned on the last day |
| 30 % of the test wells use rare page layouts, and these score 8 points lower | unfamiliar layouts are tracked separately from here on |
| Our lines sat **half a mask cell beside the ink**, and the file rounded coordinates | fixed: +0.21 on the board, exactly as measured before |

The registration bug had been there since day 1. The round-trip test had used perfect masks, where an offset of one pixel stays inside the 4 px tolerance.

On 7 December a self-imposed rule paid off for the first time. A new pair of models had to beat fixed thresholds *before* it could be submitted; it failed, and was not submitted. The same afternoon a side branch, 15,000 steps on labelled **and** machine-labelled wells, gave the first real step in days: 0.9017 with a single model. Three such models fused: **0.9049, third place.**

## Phase 3 - Bundles (8 December)

A fourth and fifth model added nothing: fusion was saturated. The next block on the list were bundles of 8 to 11 strands. A specialist on stretched crops gave little (0.9053). Showing it **one ink colour at a time** traced strands far better, but replacing the candidates confused the keep/drop stage. Transplanting only the geometry solved that: 0.9065, second place. A model trained with hard wells brought 0.9070.

Two expensive ideas (a colour model for the whole page, 40 GPU-hours of cross-fitting) were closed with cheap tests first. So was reading the printed curve names with OCR: only 8.5 % of the curves carry one, and these are almost always annotated anyway.

## Phase 4 - The metric counts points, not rows (10 and 11 December)

After a pause we were third. A complete review of all assumptions, with nine separate analyses, confirmed that nothing visible in a scan predicts the annotator's choice any better, and it turned up something new: **precision is a share of the submitted points**. Drawing reliable sideways stretches several times raised the held-out score by 0.36 to 0.45 points.

The first file (16.2 GB) exceeded the memory of the scorer. Byte-efficient strokes, then joins that only pay once precision is cheap, then more strokes in short wells led to 0.9113 on one day.

## Phase 5 - Adapting to the test images (12 to 15 December)

To measure unfamiliar layouts honestly, one model was trained **without 925 wells of 184 layouts**. Its most important result was sobering: the same recipe with another seed differed by 0.65 points on these wells. Single comparisons below that are noise. **Decision:** from now on only whole chains of five models are compared.

| Chain | Question | Public | Private |
|---|---|---|---|
| t | 8,000 steps with test images drawn twice | 0.9118 | 0.9184 |
| x | the same with new seeds | 0.9119 | 0.9177 |
| z | aimed at unfamiliar layouts | 0.9090 | 0.9168 |
| g | half the dose | 0.9112 | **0.9196** |
| u | a second round | 0.9101 | 0.9179 |

One combination reached 0.9128 and first place. The analysis in the journal says on the same day that most of its lead was noise; the private score (0.9182) confirms it. On 15 December everything was packed into notebooks that reproduce the submitted file byte for byte, and work paused.

## Phase 6 - The last two days (19 and 20 December)

By 19 December four teams had passed us; the top stood at 0.9172. The way back came from asking which earlier decisions had been made *under conditions that no longer held*. Since strokes had made precision cheap, everything that trades precision for recall had to be tuned again:

1. **Repeated tracks** (0.9131): 24, later 27 test scans print the same track side by side; predicted on a single copy instead.
2. **Strokes where twelve models agree** (0.9137), then on rows chosen by a **learned ranker** (0.9154).
3. **Learned fill and joins, strokes on smooth curves** (0.9167).
4. **Track edges**: 0.8 points of "spurious" curves belong to tracks nobody annotated and only touch the zone next door. Left out at first (0.9172), then split into pieces the metric ignores.
5. For that selector, a **helper model that had never seen 1,499 labelled wells** supplied more examples: **0.9192, first place.**

The same helper then showed the **blind spot** of the whole project. All keep/drop models had been trained and judged on the same 415 wells. On other batches they lost 0.3 to 0.5 points, and the held-out batch could never have shown it. Three earlier conclusions ("this stage is not limited by data", on 8, 11 and 20 December) were wrong for that reason. One model pooled over about 4,000 labelled wells replaced them.

A full replay on 2,957 unseen wells predicted a gain between 0.05 and 0.4 points. The last submission brought +0.12 on the public and **+0.18 on the private board: 0.9204 and 0.9283, first on both.**

## Final standings

725 teams. Private board, with the final public score of the same team:

| Rank | Team | Private | Public |
|---|---|---|---|
| **1** | **Aneesh (this repository)** | **0.9283** | **0.9204** (1st) |
| 2 | Sample_name_1 | 0.9267 | 0.9191 (2nd) |
| 3 | Gleb | 0.9251 | 0.9187 (3rd) |
| 4 | Youssef Aboelwafa | 0.9237 | 0.9108 (15th) |
| 5 | Salty Taro | 0.9208 | 0.9181 (4th) |
