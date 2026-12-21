# 7. The large files on Hugging Face

Everything too large for git is in the dataset **[aneeshm44/rogii-wellbore-curve-tracing-1st-place](https://huggingface.co/datasets/aneeshm44/rogii-wellbore-curve-tracing-1st-place)**. All of it was produced by our own models and scripts.

**Not included:** the scans, the annotations and tables derived from them. The rules of the competition do not allow passing them on; the organisers confirmed that both datasets stay available on Kaggle. The packages rebuild everything they need from the originals (`RUN_PREP=True`).

<!-- tree -->
| Folder | Files | Size | Content |
|---|---|---|---|
| `models/` | 26 | 6.0 GB | 24 networks (EMA weights) and their common start point |
| `dumps/` | 37 | 5.5 GB | raw predictions of 15 models: held-out wells, test wells, unseen labelled wells |
| `bundle/` | 8 | 0.5 GB | strands of the bundle specialists, region tables |
| `pseudo/` | 7 | 11.3 GB | seven sets of machine labels used for self-training |
| `extra/` | 4 | 0.0 GB | lists of the wells each helper model never saw |
| `final_stage/` | 75 | 12.0 GB | test-side results and learned models of the final run |
| `intermediate/` | 51 | 9.1 GB | merged candidates of every model, members of the two fusions |
| `submissions/` | 53 | 31.1 GB | all 50 submission files, two variants, keep/drop models of the earlier files |
| `research_tables/` | 14 | 0.2 GB | raw results of the experiments, mostly scores per well |
| `research_predictions/` | 6 | 0.4 GB | further predictions: bundle specialist, row confidences, early test runs |
| `research_models/` | 1 | 0.0 GB | about 40 variant models that were tried and not used |
| `logs/` | 2 | 0.0 GB | GPU and memory usage of every training run, logs of the package runs |

Total: 76 GB.
<!-- /tree -->

## `models/` - 24 networks and the start point

One folder per model with `final.pt`: a dictionary with `ema` (529 to 541 float32 tensors), `cfg` (the full training configuration) and `step`. The weights are the averaged (EMA) ones that were used for every prediction. `a01r_init_r3.pt` is the common ancestor.

| Group | Models | Role in the final file |
|---|---|---|
| Lineage | `c01_r3`, `c03_long`, `c04_st`, `c05_st`, `c10_long`, `c11_st`, `c12_long` | parents, needed only for training |
| 1-bit scans | `d10_cst`, `d11_cst`, `d12_cst`, `e22_cst`, `g31_cst` | fusion for 1-bit scans |
| Test-adapted | `d10t`, `d10x`, `d11h`, `d12t`, `e22t`, `g31t` | fusion for all other scans |
| Bundles | `r51_rib`, `r53_ribc` | geometry inside bundles |
| Independent | `i02_s201` | twelfth source of paths |
| Helpers | `x09_s301`, `x06_s302`, `x03_s303` | candidates on labelled wells they never saw |

```python
import json, sys, torch
sys.path.insert(0, "solution/code")
from lib.model import CurveFormer
ck = torch.load("models/d10t/final.pt", map_location="cpu", weights_only=False)
print(ck["step"], json.dumps(ck["cfg"], indent=1)[:400])
```

To trace scans with a model, use `lib/infer.py` as in cell 3 of the notebook (`dump_models`): it takes a checkpoint, a list of wells and an output folder.

## `dumps/` - raw predictions

`<model>__pred_<tag>.tar`, one `.npz` per well. Tags: `fvall` = the 415 held-out wells, `ftest` = the 1,000 test wells, `fx` = labelled wells a helper never saw, `fmask` = scans with repeated tracks, one copy visible, `rvall` / `rtest` = the run of `d10t` that also stores row confidences (`rowp/`) and query embeddings (`emb/`).

| Array | Meaning |
|---|---|
| `ya`, `yb`, `n`, `R` | first and last row of each window, number of candidates, number of mask rows |
| `prob`, `qual`, `msc`, `zfrac` | class score, predicted match quality, mask score, share inside the predicted zone (per candidate) |
| `lo`, `hi` | x-interval per mask row in cells of 2 px, -1 where the curve is absent; stored window after window |
| `mult`, `endr`, `zcol` | count head, evidence for curve ends per row, zone profile over x |
| `plo`, `phi`, `PR` | intervals in the context rows, used to link windows |

`lib/infer.py: load_dump` turns a file back into a list of windows.

`dumps_versions/s75/` and `dumps_versions/s82/` hold the earlier versions of the `fmask` predictions (31 and 34 instead of 35 scans; one scan with a different border) that the packages `s75` and `s81_s82` were built with. `get_artifacts.py --version s75|s82` puts them in place.

## `bundle/` - strands of the specialists

`r51_*` (all colours together) and `r53_*_col` (one ink colour at a time) for the held-out and test wells, one file per bundle region, plus the region tables `regions_*.parquet`. The regions come from predictions, not from annotations.

## `pseudo/` - machine labels for self-training

Each set has `wells.parquet` (id, size, scan type, zone rectangles, share of certain windows, source) and `npz/<well>.npz` with the polylines (`pts`, `part_len`, `part_curve`). Names: `sNN` = submission whose fusion made the labels, `h06_l02` = keep above 0.6 and skip windows with candidates between 0.2 and 0.6, `carve` = cut out only the affected tracks.

| Set | Used by |
|---|---|
| `s04m_h06_l02` | `c04_st` |
| `s06_carve` | `c05_st` |
| `s11_h06_l02` | `c11_st`, `d10_cst` |
| `s13_h06_l02` | `d11_cst`, `d12_cst` |
| `s14_h06_l02` | `e22_cst` |
| `s14_carve` | `g31_cst` |
| `s24_carve` | all test-adapted, independent and helper models |

## `extra/` - lists of wells

Ids of the labelled wells that each helper model never saw. `ex_b01_b05r` is the full list of 900 wells left out for `x03_s303`, `px_b01_b05r` the 568 of them that were predicted and used.

## `final_stage/` - inside the last run

For readers who want to study or change the last steps without running the whole package.

- `fs/s52p__mtest.tar`, `fs/s24p__mtest.tar`: the two fusions on the test set, geometry (`.npz`) and scores (`fusedf.parquet`: member scores `p0`-`p5`, fused score `f`); `*_mval.tar` the same for the held-out wells; `single_copy.tar` the repeated-track scans.
- `fx/*.tar`: test-side tables and decisions: rows for strokes (`rk_test`, `rk_t`), smooth curves (`th_test`, `th_p_t`), paths of all twelve models (`alt12_t`), fills (`alt_acc_t`), joins (`join_p_t`), edges (`split_p_t`), scores of the pooled model (`pool`).
- `learned_models/`: the small models as text files: `pool/pooled_0.ubj` (XGBoost keep/drop), `keep_drop_own/` (LightGBM per tracing model), `rk/`, `th_p/`, `alt_acc/`, `join_p/`, `split_p/`.
- `dup/`: the detected repeated tracks and their first copies.

## `intermediate/` - candidate sets between the raw predictions and the fusion

The slowest part of the rebuild is turning raw predictions into merged candidates. These are the results of that step, geometry and scores only.

- `merged/<name>.tar`: candidates of one model after merging overlapping windows, for the 415 held-out wells (`val/`) and the 1,000 test wells (`test/`), with the keep/drop scores of the pooled model (`cands_s2p.parquet`: `id`, `ya` = first row of the window, `k` = candidate, `s2` = score). The name is the pipeline name plus the model: `s28s_d10t` is `d10t`, `s20s_d10r53f`, `s28s_d10tr53f` and `s52s_d10xr53f` are `d10_cst`, `d10t` and `d10x` with the bundle strands of `r53_ribc` put in. `*_fmask` = the single-copy images of the 27 scans with repeated tracks.
- `fusion_members/`: the members of the two fusions with short gaps filled, in the order of the scores `p0`, `p1`, ... `s24p` (1-bit scans): `d10_cst` with bundles, `d11_cst`, `d12_cst`, `g31_cst`, `e22_cst`. `s52p` (other scans): `d10t` with bundles, `d10x` with bundles, `d11h`, `d12t`, `g31t`, `e22t`. `i02` is the independent model that votes on fills and joins.
- `bundle_hybrid/`: raw predictions of the three base models after the transplant of the bundle strands.

The candidate tables with the 98 features are not included because they also hold the match with the annotation; `tools/stage2.py` rebuilds them.

## `submissions/` - all files

`all/NN_name.zip` are the 50 files as uploaded to Kaggle, `not_submitted/` two variants of the final file (without the third helper model; strokes with factor 8.5). `keep_drop_models.tar` holds the LightGBM keep/drop models of the earlier files and of candidates that were only tested, one folder per name in `submissions/manifests/`, with the curve counts per well (`*.stats.csv`). Scores, content and checksums: [submission table](tables/submissions.md).

## `research_tables/` - raw results of the experiments

One archive per folder of `research/experiments/`: scores per well for more than a thousand evaluated variants (`s` = score of the well, `raw` = the same without strokes or fills, `t35` / `t40` = at that keep threshold), learning curves, scores of keep/drop variants per candidate (`id`, `ya` = first row of the window, `k` = candidate, `q` = log-odds) and trained variants of the small models. With them, paired comparisons can be repeated without computing anything again:

```python
import pandas as pd
a, b = (pd.read_parquet(f"strokes_and_test_adaptation/res/{t}.parquet")["s"] for t in ("X1_20", "C_full"))   # file 49 and file 50 on the held-out wells
d = 100 * (b - a); print(f"{d.mean():+.3f} +- {d.std() / len(d) ** .5:.3f} points")
```

Tables that carry positions or labels from the annotations are left out.

## `research_predictions/` - more output of the bundle specialist

`r53_ribc` on the held-out wells in three other settings: all colours at once (`val`), the colour pass on 4,047 regions with only two close curves (`val2_col`), and the union of bundles and pairs (`val_colG`). The final file does not use them: tracing ordinary pairs colour by colour gained 0.01 points ([experiment catalogue](04_experiments.md)).

Also in this folder: `bundle_early.tar`, the first bundle experiments of 8 December (the ordinary model on enlarged regions `zs_d10`, the first specialist `sp_r51_s1000`, its colour version `col_r53_s2000`); `deep_dive_rowp.tar`, row confidences of the best model on the held-out wells used in the analyses of 10 December; `early_tests.tar`, outputs of the first test runs, the first test submission and small result tables of the first days.

## `research_models/` - models that were tried and not used

`variant_models.tar`: about 40 LightGBM models of the last two days (variants of the row ranker `rk2A`, of fill `alt_acc*`, joins `join_p*`, smooth curves `th_p*` and edges `strip_p*`), the keep/drop models of the learning-curve test (`learning_curve/m_<share>.txt`: trained on 12 to 100 % of the wells) and the first keep/drop model. The `.json` next to a model lists its features and training data. The experiment catalogue says which variant was chosen and why.

## `logs/`

- `usage_per_run.tar`: memory of the process, free memory of the machine and GPU memory every 30 seconds, one file per training run.
- `acceptance_run.tar`: all logs of the test described under [verification](06_reproduction.md#verification).
- `checksums.sha256` in the main folder lists the SHA-256 of every file.

## Licence

Everything in the dataset was made by us and is released under the MIT licence, like the code. The competition data the models were trained on belongs to the organisers, who release it for non-commercial use, research and education.
