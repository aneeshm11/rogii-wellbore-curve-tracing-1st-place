# ROGII Wellbore Curve Tracing - 1st place solution

Complete code, models, logs and experiments of the winning entry in the Kaggle competition [ROGII Wellbore curves recognition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing) (December 2026): trace every annotated curve of a scanned well log as a polyline.

| | Public (300 wells) | **Private (700 wells)** | Rank |
|---|---|---|---|
| `s96_pool`, the final file | 0.9204 | **0.9283** | **1st of 725 on both** |
| 2nd place | 0.9191 | 0.9267 | |
| 3rd place | 0.9187 | 0.9251 | |

**Models, predictions, labels and all 50 submission files:** [aneeshm44/rogii-wellbore-curve-tracing-1st-place](https://huggingface.co/datasets/aneeshm44/rogii-wellbore-curve-tracing-1st-place) on Hugging Face.

## The solution in one minute

1. **Predict a set of curves, not a pixel map.** A ConvNeXt network with 48 queries outputs one mask per curve, so several curves can share the same pixels. ([step 2](docs/02_walkthrough.md))
2. **Learn from machine labels, with a real dose.** 15,000 steps on labelled plus self-labelled scans worked where short bursts had not. ([step 3](docs/02_walkthrough.md))
3. **Trace bundles one ink colour at a time** and transplant only the geometry. ([step 4](docs/02_walkthrough.md))
4. **Decide which curves the annotator wanted** with one model trained on about 4,000 wells that its tracing model had never seen. This closed a blind spot found on the last day. ([step 5](docs/02_walkthrough.md))
5. **Correct what fixed rules get wrong:** missing stretches, track wrap-arounds, touched track edges, scans that repeat a track. ([steps 7 and 8](docs/02_walkthrough.md))
6. **Draw strokes on the most reliable rows,** because the metric measures precision on submitted points. ([step 9](docs/02_walkthrough.md))

```mermaid
flowchart LR
    A[Scans] --> B[15 tracing models] --> C[Candidates<br/>98 features] --> D[Pooled keep/drop model] --> E[Fusion per scan type] --> F[Fill, joins,<br/>edges, repeats] --> G[Strokes] --> H[Submission]
```

## Where to find what

| You want to ... | Go to |
|---|---|
| understand the task and the metric | [1. Task and metric](docs/01_task_and_metric.md) |
| understand the final method | [2. Walkthrough](docs/02_walkthrough.md) |
| know how we got there, decision by decision | [3. History](docs/03_history.md) |
| look up a single experiment | [4. Experiment catalogue](docs/04_experiments.md) |
| learn from what went wrong | [5. Lessons and private-board analysis](docs/05_lessons.md) |
| **reproduce a file, run or train the models** | [6. Reproduction guide](docs/06_reproduction.md) |
| use the models and big files | [7. Data on Hugging Face](docs/07_data_on_huggingface.md) |
| find your way in the code | [8. Code guide](docs/08_code_guide.md) and the [index of all scripts](docs/tables/scripts.md) |
| know the hardware and versions | [9. Hardware and environment](docs/09_hardware_and_environment.md) |
| see the project as a mind map | [10. Mind maps](docs/10_mindmap.md) |
| compare all 50 submissions | [Submission table](docs/tables/submissions.md) |
| look up one of 79 training runs | [Run table](docs/tables/models.md) and [`runs/`](runs) |
| read the raw notes | [Journal](journal), day by day |

## Quick start

```bash
git clone https://github.com/aneeshm11/rogii-wellbore-curve-tracing-1st-place && cd rogii-wellbore-curve-tracing-1st-place
pip install -r solution/requirements.txt huggingface_hub kaggle                       # Python 3.12
python reproduce/get_artifacts.py rogii_artifacts --what cpu                          # our predictions, ~12 GB
# download the competition data from Kaggle into rogii_data (see the reproduction guide), then:
bash reproduce/run.sh solution rogii_data rogii_artifacts run_final RUN_PREP=True     # CPU, about 5 hours
```

## Five findings that may help elsewhere

- **A step that is trained and judged on the same small set can hide its own weakness.** Ours lost 0.3 to 0.5 points on all other data, and our validation could not show it.
- **Ask again when conditions change.** Two ideas that had lost points in week one gained points in week three, after another step had changed what errors cost.
- **Measure the seed noise before comparing recipes.** Two runs of the same recipe differed by 0.65 points on unfamiliar layouts.
- **A good validation set beats a small public board.** Our held-out score correlates with the private score at 0.994, and among near-identical files it was the better guide by far.
- **Bound an idea before you build it.** An oracle that takes an hour saved us from several projects of days.

## Data and licences

- The scans and annotations belong to the organisers and are **not** part of this repository or the dataset. They are available on Kaggle for non-commercial use.
- Everything made by us - code, models, predictions, machine labels, submission files, documentation - is released under the [MIT licence](LICENSE). The models were trained on the competition data, which its owners release for non-commercial use, research and education; if you plan more than that, check their terms.
- Thanks to the organisers for an unusually well-documented competition, and to the authors of PyTorch, timm, LightGBM and XGBoost.
