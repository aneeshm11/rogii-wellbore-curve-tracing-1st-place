# Package: file 40 (public 0.9078, private 0.9138)

The same models and fusions as `s52a1_with_strokes`, written with the standard decoder: jumps up to 64 px, gaps up to 2 rows, every point once. The difference between both files is the effect of the strokes.

MD5 of the CSV `7e9ff059ac4815958db4bb39a2f3db69`.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s52a1_without_strokes <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
