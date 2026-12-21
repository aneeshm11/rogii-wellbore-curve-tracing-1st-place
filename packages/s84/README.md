# Package: `s84_x09` (file 49, public 0.9192, private 0.9265)

The final method before the pooled keep/drop model: every tracing model has its own classifier, fitted on the 415 held-out wells. Strokes with factor 8.5.

Rebuilt from the published artifacts bit for bit on 20 December: MD5 of the CSV `ad4a0273a062881989902871bd3ac888`.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s84 <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
