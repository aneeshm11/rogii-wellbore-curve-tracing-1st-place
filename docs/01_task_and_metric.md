# 1. The task and what the metric rewards

## The task

Input is a scanned **well log**: one image per well, about 1,100 to 1,700 px wide and up to 280,000 px tall. Output are the **curves as polylines**. The training set has 5,913 labelled wells in 12 batches (44,775 annotated curves), the test set 1,000 wells: 300 count for the public board, 700 for the private one.

Four properties of the data shaped everything that follows.

| Property | Number | Consequence |
|---|---|---|
| Annotators did not trace every curve | inside the annotated tracks, 41 % of the red and 39 % of the blue ink does not belong to an annotated curve | *Choosing* curves is as important as tracing them |
| Curves run in bundles and coincide | 29.5 % of windows hold two annotated curves that overlap by F >= 0.5; 11.6 % hold two that are indistinguishable | The model must be able to put several curves on the same pixels |
| Every annotated curve is a function x(y) | not one upward step in 44,775 curves | A curve can be stored as one x-interval per pixel row, without loss |
| The test set has other scan types | 1-bit scans 5.3 % -> 19.2 %, palette scans 4.5 % -> 18.4 %, RGB 81 % -> 57 % | A plain validation mean is about 1 point too optimistic |

A second shift was found on 6 December: 30 % of the test wells use a page layout (width + scan type) with fewer than 20 labelled relatives, against 17.6 % in our validation batch.

## The metric: Curve-PQ

Per window of 1,600 rows, inside the (hidden) zone in which annotators worked:

```
S = sum of F over matched pairs / (pairs + 0.5 * missed + 0.5 * spurious)
```

`F` is the harmonic mean of precision and recall of points resampled every pixel along the polylines, with a tolerance of **4 px**. Curves are matched one to one; a pair counts from `F >= 0.5`. Windows are averaged per well, wells are averaged at the end.

Before training anything we measured what the metric rewards, by scoring edited versions of the true annotation ([journal, 4 December](../journal/2026-12-04.md)):

| Edited annotation | Score | What we learned |
|---|---|---|
| unchanged | 1.0000 | |
| shifted by 3 px | 0.999 | accuracy is free up to 3 px ... |
| shifted by 5 px vertically | 0.584 | ... and then there is a cliff |
| near-duplicate curves removed | 0.939 | coincident curves must be emitted twice |
| sideways stretches >= 50 px removed | 0.919 | spikes matter |
| gaps bridged by straight lines | 0.980 | gaps must be predicted |
| one x-interval per two rows (stride 2) | 0.9996 | masks at half resolution lose nothing |
| cut at every window border | 0.9998 | windows are independent: identity across windows is irrelevant |

Details that became important later:

- **Runs shorter than 50 px inside the zone are dropped**, separately for every piece of a curve (used in step 8 of the [walkthrough](02_walkthrough.md)).
- **Precision is a share of the submitted points.** A stretch that is drawn twice counts twice, while recall counts each annotated point once. Re-drawing reliable rows therefore raises the precision of a pair. We found this on 10 December; together with the split track edges it is worth about 1.1 points in the final file, and it is described in full in steps 8 and 9.
- A well counts once, however short it is, so work on short wells is cheap.

## How we measured progress

- **Batch 12 (415 wells) was never trained on** by any tracing model. All decisions were taken with the official metric on it.
- Two numbers are always reported: the plain mean and the mean **re-weighted to the test set's mix of scan types**.
- Comparisons are **paired per well**, with standard error, on both random halves and separately for familiar and unfamiliar layouts.
- In the end this paid off: over the 32 submissions with a measured held-out score, it correlates with the **private** score at 0.994 ([analysis](05_lessons.md)).
