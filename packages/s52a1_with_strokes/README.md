# Package: `s52a_1_pm_j256` (files 31 and 39, public 0.9128, private 0.9182)

Six test-adapted models for colour, palette and gray scans, five earlier ones for 1-bit scans; rule-based strokes on the widest rows, factor 3.5, joins up to 256 px.

Rebuilt bit for bit: MD5 of the CSV `b015ae1e2131a0a25c28dcd1779239b4`.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s52a1_with_strokes <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
