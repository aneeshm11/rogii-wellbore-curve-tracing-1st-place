# Package: `s75_th` (file 46, public 0.9167, private 0.9246)

First version with ranked rows, learned fill, learned joins and strokes along smooth curves.

**Not verified end to end.** Our check run on 20 December stopped at cell 11 because `final/make_masked.py` did not create its output folder; that line is fixed here, as it was in all later packages, but the package has not been run again. The submitted file has the CSV MD5 `e805ae348b504acd74166ed6ff4b48a1`. It was built with an older version of the single-copy predictions: `python reproduce/get_artifacts.py <artifacts> --what cpu --version s75`.

Run it like the final package:

```bash
bash reproduce/run.sh packages/s75 <competition data> <artifacts> <run folder> RUN_PREP=True
```

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../../docs/06_reproduction.md).
