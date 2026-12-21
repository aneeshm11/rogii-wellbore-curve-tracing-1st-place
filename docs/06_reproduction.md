# 6. Reproduction guide

Five levels, from "look at the file" to "train everything". Each one says what you need and how long it took us.

| Level | You need | Time | Result |
|---|---|---|---|
| [A. Use the files](#a-use-the-submission-files) | a browser | minutes | all 50 submission files |
| [B. Rebuild the final file](#b-rebuild-the-final-file-cpu) | CPU machine, 128 GB RAM, ~250 GB disk | ~45 min preparation + ~4.5 h | `s96_pool` from the published predictions |
| [C. Run the tracing models yourself](#c-run-the-tracing-models-gpu) | + one GPU with 40 GB or more | + ~1 day | predictions, then level B |
| [D. Train the models](#d-train-the-models-gpu) | + one GPU with 80 GB | + about 5 days on one card | all 24 models |
| [E. Earlier submissions](#e-earlier-submissions) | as B | 2-5 h each | `s84`, `s82`, `s81`, `s75`, `s52a1` |

## Set-up (levels B to E)

```bash
git clone https://github.com/aneeshm11/rogii-wellbore-curve-tracing-1st-place && cd rogii-wellbore-curve-tracing-1st-place
python -m venv .venv && source .venv/bin/activate          # Python 3.12
pip install -r solution/requirements.txt huggingface_hub kaggle
```

**Competition data.** The scans and annotations belong to the organisers and must not be redistributed, so you download them from Kaggle after accepting the rules (103 GB, both training and test images):

```bash
kaggle competitions download -c rogii-2-wellbore-curve-tracing -p rogii_data && unzip -q rogii_data/*.zip -d rogii_data
```

The folder must directly contain `metric.py`, `sample_submission.csv`, `train_manifest.csv`, `train_curves_b01.csv` ... `b12.csv`, `train_images_b01` ... `b12`, `test_images_01` and `test_images_02`.

**Our data** (models, predictions, labels) comes from [Hugging Face](07_data_on_huggingface.md):

```bash
python reproduce/get_artifacts.py rogii_artifacts --what cpu      # or gpu, train, all
```

## A. Use the submission files

`submissions/all/` in the dataset holds every file as uploaded, `docs/tables/submissions.md` says what is in them, `submissions/index.csv` has the MD5 of each CSV. A single file is enough to inspect our curves: every row is a well id and a JSON list of polylines.

```bash
python reproduce/check_submission.py 50_s96_pool.zip rogii_data 3c7778a49020756c45efecb9de720151
```

## B. Rebuild the final file (CPU)

```bash
bash reproduce/run.sh solution rogii_data rogii_artifacts run_final RUN_PREP=True
python reproduce/check_submission.py run_final/out/final_s96/submission.csv.zip rogii_data 3c7778a49020756c45efecb9de720151
```

`run.sh` runs the notebook `solution/rogii_final_s96.ipynb` without Jupyter; you can just as well open it, set the paths listed in `solution/README.md` and run all cells. What happens, cell by cell:

| Cell | Content |
|---|---|
| 0-1 | paths, resource limits, helpers that start every step as its own process |
| 2 | preparation from the raw data (`RUN_PREP=True`: annotation tables, image store of 34 GB, agreement of annotation and ink) |
| 3-4 | functions for training and prediction; run only with `RUN_TRAIN` / `RUN_DUMPS` |
| 5-7 | candidate tables and own keep/drop models of the five models for 1-bit scans, bundle geometry |
| 8-9 | the same for the six adapted models; tables of the helper models; misplaced annotations; **pooled keep/drop model** |
| 10 | the two fusions |
| 11 | scans with repeated tracks |
| 12 | tables for fill, joins, edges and strokes |
| 13 | their models |
| 14 | the submission file |
| 15 | check with the official parser |

Useful to know:

- **Restarting.** `reproduce/run.sh <...> 12 15` runs a range of cells, but later cells need the variables of earlier ones. The preparation is only needed once; leave out `RUN_PREP=True` afterwards.
- **Resources.** On machines with more than 400 GB RAM every process is limited to 10 cores and 50 GB; otherwise all cores are used. The steps start up to three processes at a time.
- **Exactness.** Everything after the predictions is deterministic. The package of `s84` rebuilt its file bit for bit. See [verification](#verification) for the final package.

## C. Run the tracing models (GPU)

```bash
python reproduce/get_artifacts.py rogii_artifacts --what gpu
bash reproduce/run.sh solution rogii_data rogii_artifacts run_gpu RUN_PREP=True RUN_DUMPS=True
```

One model needs 35 to 50 minutes for the 1,000 test wells on an H100 and about 30 GB of GPU memory. `RUN_DUMPS` covers all models, the row confidences, the bundle specialists (13 minutes for the colour pass) and the single-copy images. Results differ from ours in the last digits (bf16 arithmetic, batch composition); we saw score differences below 0.001 for the same candidates.

## D. Train the models (GPU)

```bash
python reproduce/get_artifacts.py rogii_artifacts --what train
python reproduce/make_bundle_tables.py run_final/work rogii_artifacts/bundle        # bundle regions and strand colours from the annotations, needs the preparation of level B
bash reproduce/run.sh solution rogii_data rogii_artifacts run_train RUN_PREP=True RUN_DUMPS=True RUN_TRAIN=True
```

- `solution/code/configs/lineage.json` holds parent, steps, learning rate, seed, label set and library version of all 24 models; `solution/code/libv/` holds the exact code version each was trained with. We checked that every version starts and trains from this package.
- About 10 images per second on an H100 with 70 GB of memory: 8,000 steps take 2 hours, 30,000 steps 8 hours.
- `make_bundle_tables.py` writes the training tables of `r51_rib` and `r53_ribc`. They are derived from the annotations and therefore not part of our dataset; the script reproduces ours exactly.
- Expect run-to-run differences: two seeds of the same recipe differed by 0.65 points on unfamiliar layouts, while fusions of five models were stable within 0.2.

## E. Earlier submissions

| Package | Rebuilds | Public / private | CSV MD5 |
|---|---|---|---|
| `packages/s84` | file 49 | 0.9192 / 0.9265 | `ad4a0273a062881989902871bd3ac888` |
| `packages/s81_s82` | file 48, and `s81` (never submitted) | 0.9071 / 0.9160 | `e41fb4aa97c9f93d185fe1c6ead50951`, needs `--version s82` |
| `packages/s75` | file 46 | 0.9167 / 0.9246 | `e805ae348b504acd74166ed6ff4b48a1`, needs `--version s75`; not verified, see below |
| `packages/s52a1_with_strokes` | files 31 and 39 | 0.9128 / 0.9182 | `b015ae1e2131a0a25c28dcd1779239b4` |
| `packages/s52a1_without_strokes` | file 40 | 0.9078 / 0.9138 | `7e9ff059ac4815958db4bb39a2f3db69` |

```bash
bash reproduce/run.sh packages/s84 rogii_data rogii_artifacts run_s84 RUN_PREP=True
```

`s75` and `s81_s82` were built before the last correction of the single-copy predictions (one scan's border, three scans more). Use a separate artifacts folder for them and download it with `--version s75` or `--version s82`; everything else is identical.

The submissions before 12 December were built by queues of single scripts, not by a package. Their recipes are documented to the level of commands: the [pipeline manifest](../journal/pipeline_manifest_12-08_12-15.md) for files 11 to 38, the [journal](../journal) for files 1 to 10, the scripts in [`research/`](../research). The models `d10_cst`, `d11_cst`, `d12_cst`, `g31_cst`, `e22_cst` and the bundle specialists are published, so files 11 to 22 can be rebuilt without training, apart from `e21_cst` (files 12 to 14), which has to be trained from `runs/e21_cst/cfg.json`.

## Verification

What we checked after the competition, from the position of somebody who only has this repository, the public dataset and the competition data (21 December 2026):

| Check | Result |
|---|---|
| Fresh Python environment from `solution/requirements.txt` | installs and imports |
| `get_artifacts.py --what cpu` without a login | 12 GB in under 2 minutes |
| Preparation from the raw scans (`RUN_PREP=True`) | all 6,913 image stores **byte-identical** to the ones used in the competition, annotation tables equal; 41 minutes with 8 processes |
| `make_bundle_tables.py` | all three tables equal to the originals |
| Published checkpoints | all tensors bit-identical to the trained ones; only the folder names in the stored configuration were replaced by neutral ones |
| Package `s84` (file 49) | CSV rebuilt **bit for bit** on 20 December |
| Package `s52a1_with_strokes` (files 31 and 39) | CSV rebuilt **bit for bit** on 15 December |
| Package `s81_s82` (file 48) | CSV rebuilt **bit for bit** on 20 December, with the single-copy predictions of `--version s82` |
| Package `s75` (file 46) | **not verified**: the check run of 20 December stopped at cell 11 because a folder was not created; the line is fixed, the package was not run again |
| **Final package `s96_pool` (file 50), complete run** | **bit for bit**: CSV MD5 `3c7778a49020756c45efecb9de720151` = the submitted file, 1,000 wells, official parser ok. 4 h 26 min after the preparation, every process limited to 10 cores and 50 GB. Logs: `logs/acceptance_run.tar` on Hugging Face |

**One table is not exactly repeatable.** `prep/agree.py` measures for every training well how well annotation and ink agree, on randomly placed windows whose seed depends on Python's string hash and therefore changes with every start. Only training uses it, to leave out wells with a low agreement; the final file does not depend on it. In our repetition 23 of 5,498 training wells were left out, as in the original run, and two of them were different ones. Set `PYTHONHASHSEED=0` if you want the same table every time.
