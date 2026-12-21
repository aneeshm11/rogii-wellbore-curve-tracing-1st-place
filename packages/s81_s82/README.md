# Package: `s82_nostroke` (file 48, public 0.9071, private 0.9160) and `s81_rep26` (not submitted)

Learned fill and joins, track edges left out, 26 scans with repeated tracks. `s82` uses the standard decoder, `s81` adds ranked strokes.

Both files were rebuilt; 0 of 1,000 wells differ.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s81_s82 <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
