# 10. Mind maps

GitHub renders the diagrams on this page. Every branch leads to a section of the [experiment catalogue](04_experiments.md).

## The whole project

```mermaid
mindmap
  root((Curve tracing<br/>0.9283 private))
    Understand
      Metric
        Oracles before training
        4 px tolerance
        Windows are independent
        Precision counts points
      Data
        5,913 labelled wells
        Curves left out on purpose
        Bundles and coincident curves
        Scan types shift
        Rare page layouts
      Validation
        Batch 12 never trained on
        Re-weighted to the test
        Paired per well
        Seed noise 0.65
    Trace
      CurveFormer
        One mask per curve
        Row-wise loss
        Zone-aware negatives
      Longer training
        Saturates at 30k steps
      Self-training
        Short bursts do little
        15k steps work
        Test images twice
        Not for 1-bit scans
      Bundles
        Stretched crops
        One ink colour at a time
        Transplant geometry only
    Decide
      98 features
      Late fusion
        Three to five members
        Per scan type
      Blind spot
        Trained and judged on 415 wells
        Helpers with unseen wells
        One pooled model
    Correct
      Registration bug
      Learned fill
      Learned joins
      Track edges
      Repeated tracks
    Strokes
      Repeat reliable rows
      Twelve models agree
      Learned ranker
      Memory of the scorer
    Prove
      Packages rebuild files
      Every file compared
      Checksums
```

## What led to what

```mermaid
flowchart TD
    O[Oracles on the metric] --> M[Set of masks instead of a pixel map]
    M --> S2[Largest loss: which curves to keep] --> K[Second stage]
    K --> F[Forensics: well by well]
    F --> R[Half-cell registration error found]
    F --> L[Labelled wells are the limit]
    L --> ST[Self-training with a real dose]
    ST --> FU[Fusion of three models: 3rd]
    FU --> SAT[More members add nothing]
    SAT --> B[Bundles: one colour at a time: 2nd]
    B --> Q[All assumptions reviewed]
    Q --> P[Precision counts points] --> SK[Strokes]
    SK --> AD[Test adaptation: 1st, but noise]
    SK --> RT[What did cheap precision change?]
    RT --> RK[Ranker, fill, joins, edges]
    RK --> H[Helper model with unseen wells: 1st]
    H --> BS[Blind spot of the keep/drop stage]
    L -.same cause, seen 14 days earlier.-> BS
    BS --> W[Pooled model: 1st public and private]
```

## Closed doors

Ideas that were tested and add nothing for this data. Each has numbers in the catalogue.

```mermaid
mindmap
  root((Closed))
    More of the same
      Larger backbone
      More fusion members
      More supervised steps
      Second adaptation round
    More context
      Whole page as input
      Half-size view
      Transformer over candidates
      Neighbouring windows
    More information
      Printed curve names
      File metadata
      Wells with the same layout
      Query embeddings
    Rules
      Cut at section borders
      Trim at neighbouring tracks
      Colour or order inside bundles
      Thresholds per scan type
    Test time
      Mirrored views
      Enlarged scans
      Averaged geometry
```
