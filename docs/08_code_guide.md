# 8. Code guide

```
solution/                 the final package: notebook, code, configurations (start here)
packages/                 packages of earlier submissions, same structure
reproduce/                scripts to download, run and check (guide: docs/06)
submissions/              index.csv with all scores and checksums; manifests of the builds
runs/                     configuration, training log and validation curve of every training run
research/
  library/                the model library at the end of the project
  library_versions/       all 41 versions that training and prediction runs actually used (used_by.json maps them)
  tools/                  command-line tools: tables, second stage, fusion, pseudo-labels, analyses
  eda/                    first look at the data, oracles of the metric
  prep/                   first version of the image store script
  notes/                  literature review (and the survey notes behind it), notes on an earlier competition of the organisers
  experiments/            everything else, by phase
journal/                  the research log day by day
logs/                     logs of pipelines, package runs, storage clean-ups
docs/                     what you are reading
```

## The final package, file by file

| Path in `solution/code` | Purpose |
|---|---|
| `prep/parse_ann.py`, `build_store.py`, `agree.py` | annotation tables, image store, agreement of annotation and ink |
| `lib/model.py`, `loss.py`, `targets.py`, `data.py`, `train.py` | the tracing model: network, set loss, targets and augmentation, sampling, training loop |
| `lib/infer.py` | windows, decoding of masks to intervals, curves, chains across windows |
| `lib/ribbon.py` | bundle specialists, one ink colour at a time |
| `lib/geom.py`, `mt.py` | polylines and intervals, interface to the official metric |
| `lib/store.py`, `imio.py` | chunked image store, TIFF reading |
| `lib/guard.py` | limits on cores and memory, watchdog |
| `libv/v_*` | the exact library version each published model was trained or run with |
| `tools/merge_dumps.py`, `rescore_dump.py`, `fuse_eval.py`, `fill_table.py`, `make_sub.py` | candidate clusters, late fusion, fill rule, plain submission file |
| `tools/stage2.py` | the 98 features and the LightGBM keep/drop model |
| `tools/make_pseudo.py`, `pseudo_merge.py` | machine labels for self-training |
| `bundle/*` | transplant of bundle geometry into the base candidates |
| `final/pool.py` | **the pooled keep/drop model** |
| `final/inkall.py` | labelled wells whose annotation does not lie on the scan |
| `final/period.py`, `localrep2.py`, `exact_rep.py`, `make_masked.py`, `mask_score.py`, `gate*.py`, `repfix.py` | scans with repeated tracks |
| `final/alt_side.py`, `alt_tab.py`, `alt_sel.py` | fill: paths of twelve models, table, selector |
| `final/join_tab2.py`, `join_sel2.py` | joins of wide jumps |
| `final/strip_tab5.py`, `strip_sel7.py`, `strip_sel8.py` | track edges that touch the next zone |
| `final/rowdiag.py`, `conf_side.py`, `rk_feat.py`, `rk_lab.py`, `rk_train2.py`, `rk_pred.py` | ranking of rows for strokes |
| `final/th_feat.py`, `th_train.py` | cells for strokes along smooth curves |
| `final/alt_var.py`, `variants_g1.py`, `build_test.py`, `fastbuild.py` | putting it all together: curves, strokes, the file |

The packages were generated from the research scripts: comments removed, absolute paths replaced by environment variables, unused options cut. The commented originals are under `research/`.

## Experiments by folder

| `research/experiments/` | Phase | Content |
|---|---|---|
| `first_days` | 4-7 Dec | oracles, geometry diagnosis, tests of single ideas |
| `fusion_and_selftraining` | 7-8 Dec | queues for the GPU, pipelines per model, late fusion, member lists (`mf_*.txt`), pseudo-label sets |
| `bundle_strands` | 8 Dec | regions, specialists, transplant, colour analysis |
| `loss_decomposition`, `missing_candidates` | 7-8 Dec | where the points are lost, window by window |
| `deep_dive_1210` | 10 Dec | the nine analyses that led to the strokes |
| `strokes_and_test_adaptation` | 11-15 Dec | stroke variants, joins, ruler for unseen layouts, chains of adapted models |
| `gpu_queue_1211`, `gpu_queue_final_days` | 11-20 Dec | what ran on the GPUs, in which order, with usage logs |
| `repeated_tracks` | 19-20 Dec | detectors, single-copy run, gate |
| `final_two_days` | 19-20 Dec | everything of the last two days: ranker, fill, joins, edges, helper models, pooled keep/drop model |
| `package_builders` | 15-20 Dec | generators of the packages, notebook runners, checks |
| `package_drafts` | 20 Dec | three drafts of the final package that were not submitted: the files that differ from `solution/` |
| `early_tests` | 4-6 Dec | first runs of the pipeline: smoke tests, link and probability probes, oracle grids, a backup of the library from 4 December |
| `side_tests` | 8 Dec | the bundle idea with the ordinary model on enlarged regions, before a specialist was trained; the model that reads printed curve names |
| `twins`, `board_and_forum_readers`, `board_watcher` | | small helpers |

A one-line description of each of the scripts: [index](tables/scripts.md).

## Running research scripts

They are published as they were used and expect this layout, which you can create with links:

| Path in the scripts | Content |
|---|---|
| `/workspace/rogii/data` | competition files |
| `/workspace/rogii/work` | `lib/`, `tools/`, `eda/` from `research/`, plus `ann/`, `store/` (from the preparation), `runs/`, `pseudo/` |
| `/workspace/scratch/<folder>` | the folders of `research/experiments/` under their original names (`fx` = `final_two_days`, `g1` = `strokes_and_test_adaptation`, `pkg` = `fusion_and_selftraining`, `bundle` = `bundle_strands`, `dup` = `repeated_tracks`, `gpu2` = `gpu_queue_final_days`) |
| `/workspace/env` | Python environment |

- CPU jobs: `bash cpu.sh <cores> <script> <arguments>` pins the cores and hides the GPUs.
- GPU jobs: the scripts call `bash /workspace/launch.sh <gpu> <label> <script>`. That was a small launcher of our server which ran several jobs inside one process per card. It is not part of this repository; `CUDA_VISIBLE_DEVICES=<gpu> python <script>` does the same for a single job.
