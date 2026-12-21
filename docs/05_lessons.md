# 5. What held up, what did not, and what we would do differently

## Did our measurements predict the private board?

Only now can this be checked, with the private scores of 49 files.

| Comparison | Correlation |
|---|---|
| Held-out score (re-weighted to the test's scan types) and private score, 32 files measured in their final form | **0.994** |
| Public and private score, all 49 files | 0.989 |
| Public and private score, only the 26 closely spaced files 18 to 43 (11 to 19 December) | 0.66 |
| Among the ten files of the adaptation phase: held-out fusion score and private score | **0.83** |
| Among the same ten files: public and private score | 0.46 |

- **Large steps** are visible everywhere. **Small steps** are not visible on a public board of 300 wells. There, 415 well-chosen validation wells were the better guide.
- Three times the public board contradicted the held-out wells, and each time the private board agreed with the held-out wells: joins up to 512 px (public -0.07, private +0.06), the first repair of repeated tracks (-0.02 / +0.09), half the dose of adaptation (-0.07 / +0.19 against the comparable chain).
- The cost of the adaptation on 1-bit scans was real, but smaller than the public board said: 0.08 points on the private board instead of 0.15.
- Private scores were 0.80 points higher than public ones on average (standard deviation 0.16): the private wells are simply easier.

## Decisions that paid off

1. **Measure the metric before training.** The design of the model follows from a table of oracles made in the first two hours.
2. **One batch that no model ever sees.** Even at the very end, when training on it seemed attractive. The one test of that idea (file 7) brought nothing.
3. **Bound an idea before building it.** An oracle or a cheap proxy decides whether a lever is worth days. Colour tracing for the whole page, cross-fitting, a detector for section borders and OCR were all closed that way.
4. **Fixed rules before the result.** Thresholds for a submission were written down first. The weak pair of 7 December was not submitted because of them.
5. **Ask again when conditions change.** Joins and fills lost points in the first week and gained them after strokes had made precision cheap.
6. **Judge every learned step on wells of other batches.** That single insight produced the final gain.

## Mistakes

| Mistake | Cost | Rule that follows |
|---|---|---|
| Lines half a cell off for three days | 0.2 points, and geometry experiments judged on a biased decoder | Compare the output with the annotation at pixel precision on day 1 |
| All keep/drop models trained **and** judged on the same 415 wells | about 0.3 points until the last day | See above, point 6 |
| Long self-training closed twice on tests too small to see it | about three days | Do not close a lever with an experiment that cannot resolve it |
| Validation numbers of two runs compared although they used different crops | a forecast of +1.2 that became +0.15 | One fixed evaluator for everything |
| Single-seed comparisons of training recipes | dozens of GPU-hours without a usable answer | Measure the seed noise first (here 0.65 points), then plan the experiment |
| Results read across two versions of the evaluation | a gain booked as 0.35 that was 0.11 | Same folds, same code, same day |
| Seams between log sections announced as +0.17 after one run | withdrawn within the hour: it was refit noise | Untouched wells must not move; if they do, that is the noise level |
| GPU idle for hours after a queue ended or a job crashed | several GPU-hours, four unused submissions | A finished queue must raise an alarm like a crashed one |
| OpenCV inside the shared GPU process | all data loaders deadlocked for 11 minutes | No thread pools before `fork` |
| A shortened build missed one setting | none: found by comparing all 1,000 wells | Every shortcut is compared with the full run before use |

## What remains unsolved

At 0.934 on the held-out wells, about 6.6 points are missing:

- **About 1.3 points** are wells whose annotation does not lie on the published scan: another resolution, paged PDFs, shifted crops.
- **About 4 points** are the annotator's choice of curves. Other models, larger models, embeddings, the whole page as context, neighbouring wells with the same layout, printed names, file metadata: nothing predicts it beyond what the final model uses. Scans that were annotated twice agree with each other at only 0.946.
- **About 1.3 points** are tracing inside matched pairs, mostly where the annotation pauses without a visible reason.

With more time, the clearest path is the one the last day opened: tracing models in several folds over all 5,913 labelled wells, so that *every* learned step sees thousands of wells its tracer has never seen.
