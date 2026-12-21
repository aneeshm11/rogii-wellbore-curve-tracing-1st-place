# The final package: `s96_pool` (public 0.9204, private 0.9283)

`rogii_final_s96.ipynb` rebuilds the winning file. The method is explained step by step in the [walkthrough](../docs/02_walkthrough.md), the files under `code/` in the [code guide](../docs/08_code_guide.md).

```bash
bash reproduce/run.sh solution <competition data> <artifacts> <run folder> RUN_PREP=True      # from the root of the repository
```

Result: `<run folder>/out/final_s96/submission.csv.zip`, 14.2 GB as CSV, 0.7 GB zipped, MD5 of the CSV `3c7778a49020756c45efecb9de720151`.

| Variable | Content |
|---|---|
| `RG_DATA` | competition files (`metric.py`, `sample_submission.csv`, `train_curves_b*.csv`, image folders) |
| `RG_CODE` | the `code/` folder of this package |
| `RG_ART` | the artifacts from Hugging Face (`models/`, `dumps/`, `bundle/`, `pseudo/`, `extra/`) |
| `RG_PREP` | folder with `store/`, `ann/` and `eda/` from an earlier preparation; not needed with `RUN_PREP = True` |
| `RG_WORK`, `RG_TMP`, `RG_OUT` | working, temporary and output folders |

Switches in the first cell: `RUN_PREP` (preparation from the raw scans, CPU), `RUN_DUMPS` (run the tracing models, GPU), `RUN_TRAIN` (train them, GPU-days). `reproduce/run.sh` sets all of this for you: see the [reproduction guide](../docs/06_reproduction.md).

## Settings of the final file

| Step | Setting |
|---|---|
| Keep / drop | 85 % pooled XGBoost model (1,600 trees, learning rate 0.02, 31 leaves), 15 % own LightGBM model, threshold 0.35 |
| Fusion, 1-bit scans | `d10_cst` (weight 2, geometry), `d11_cst`, `d12_cst`, `g31_cst`, `e22_cst` |
| Fusion, other scans | `d10t` (geometry), `d10x`, `d11h`, `d12t`, `g31t`, `e22t`, equal weights |
| Decoder | sweep runs of two or more cells, joins up to 256 px, gaps up to 8 rows, shift (-0.5, +0.4) px, one decimal |
| Learned joins / split edges | probability >= 0.4 / >= 0.2 |
| Strokes | 8.4 x curve length, scaled with sqrt(29 / windows of the well), best 18 % of the rows with sideways movement; smooth curves 6.5 x on their best 12 % of cells |
