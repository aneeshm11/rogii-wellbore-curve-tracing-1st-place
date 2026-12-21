# Research code

Everything that was written on the way to the final package, as it was used: scripts, job queues, notes and their outputs. What each experiment showed is in the [experiment catalogue](../docs/04_experiments.md), what each script does in the [script index](../docs/tables/scripts.md), how to run them in the [code guide](../docs/08_code_guide.md#running-research-scripts).

| Folder | Content |
|---|---|
| [`library`](library) | the model library at the end of the project |
| [`library_versions`](library_versions) | the 41 versions that training and prediction runs used; `used_by.json` says which run used which |
| [`tools`](tools) | command-line tools: candidate tables, keep/drop model, fusion, machine labels, analyses |
| [`eda`](eda) | first look at the data, oracles of the metric |
| [`prep`](prep) | the first version of the image store script |
| [`notes`](notes) | literature review and notes on an earlier competition of the same organisers |

| Experiments | Phase | Content |
|---|---|---|
| [`first_days`](experiments/first_days) | 4-7 Dec | oracles, geometry diagnosis, tests of single ideas |
| [`fusion_and_selftraining`](experiments/fusion_and_selftraining) | 7-8 Dec | queues for the GPU, pipelines per model, late fusion, member lists (`mf_*.txt`), pseudo-label sets |
| [`bundle_strands`](experiments/bundle_strands) | 8 Dec | regions, specialists, transplant, colour analysis |
| [`loss_decomposition`](experiments/loss_decomposition), [`missing_candidates`](experiments/missing_candidates) | 7-8 Dec | where the points are lost, window by window |
| [`deep_dive_1210`](experiments/deep_dive_1210) | 10 Dec | the nine analyses that led to the strokes |
| [`strokes_and_test_adaptation`](experiments/strokes_and_test_adaptation) | 11-15 Dec | stroke variants, joins, ruler for unseen layouts, chains of adapted models |
| [`gpu_queue_1211`](experiments/gpu_queue_1211), [`gpu_queue_final_days`](experiments/gpu_queue_final_days) | 11-20 Dec | what ran on the GPUs, in which order, with usage logs |
| [`repeated_tracks`](experiments/repeated_tracks) | 19-20 Dec | detectors, single-copy run, gate |
| [`final_two_days`](experiments/final_two_days) | 19-20 Dec | everything of the last two days: ranker, fill, joins, edges, helper models, pooled keep/drop model |
| [`package_builders`](experiments/package_builders) | 15-20 Dec | generators of the packages, notebook runners, checks |
| [`package_drafts`](experiments/package_drafts) | 20 Dec | three drafts of the final package that were not submitted: the files that differ from `solution/` |
| [`early_tests`](experiments/early_tests) | 4-6 Dec | first runs of the pipeline: smoke tests, link and probability probes, oracle grids, a backup of the library from 4 December |
| [`side_tests`](experiments/side_tests) | 8 Dec | the bundle idea with the ordinary model on enlarged regions, before a specialist was trained; the model that reads printed curve names |
| [`twins`](experiments/twins), [`board_and_forum_readers`](experiments/board_and_forum_readers), [`board_watcher`](experiments/board_watcher) | | small helpers |
