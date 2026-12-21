# Package: a variant of the final file with stroke factor 8.5 (not submitted)

Identical curves in all 1,000 wells; 14.27 instead of 14.20 GB. The smaller file was submitted because its size was known to pass the scorer.

MD5 of the CSV `0f00fc052ce46705b4db3fccd45935d6`.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s95c_variant <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
