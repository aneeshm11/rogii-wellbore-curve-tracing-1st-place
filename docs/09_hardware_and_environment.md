# 9. Hardware and environment

## Machine

| Part | |
|---|---|
| CPU | 2 x Intel Xeon Platinum 8468V, 88 cores / 176 threads |
| RAM | 944 GB |
| GPU | 8 x NVIDIA H100 80 GB, of which we used **one or two at a time** |
| Disk | 7 TB XFS array, shared |
| Software | Ubuntu 22.04, kernel 5.15, driver 535.154.05, Python 3.12.13, PyTorch 2.9.1 (CUDA 12.8) |

The server was shared, so every process kept to 10 cores and 50 GB, and 150 GB of RAM stayed free at all times. `lib/guard.py` enforces this: it picks free cores, sets thread limits and stops a job before it crosses a limit.

## What it took

| | |
|---|---|
| Training, all 79 runs | 190 GPU-hours |
| - of these the 24 published models | 73 GPU-hours |
| Longest single run | 8.9 hours (`e01_cnb`, 36,000 steps, ConvNeXt-B) |
| Memory in training | 67 to 75 GB (batches of 15.9 million pixels, bf16) |
| Speed in training | about 10 crops of 1,024 rows per second, 0.94 s per step |
| Prediction | 1,000 test wells = 39,259 windows in 35 to 50 minutes per model, ~30 GB |
| Keep/drop model for one tracing model | 2 to 3 minutes on 8 cores |
| Complete package on the CPU | 4 to 5 hours |

During the last two days one card was in use around the clock, at 87 % average utilisation (1,607 samples, one per minute; `research/experiments/gpu_queue_final_days/usage.log`).

**A smaller machine is enough for most of it.** Rebuilding the file needs no GPU. Prediction took about 30 GB with our settings; a smaller `px_budget` lowers that. Training was designed for 80 GB; with less memory, reduce `px_budget` and `max_bs` and lengthen the schedule accordingly.

## Python packages

`solution/requirements.txt` lists the exact versions. Notes:

- XGBoost 3.4.1 is built for CUDA 13 and silently falls back to the CPU on older drivers. All our fits ran on the CPU.
- The image store is written with zstd through `pyarrow`; no extra codec is needed. TIFFs are decoded by Pillow.
- Data loaders use `fork`. Do not call OpenCV or start other thread pools in the parent process before it.
- The first training or prediction run downloads the ImageNet weights (`convnext_small.in12k_ft_in1k`) through `timm`.

## Practices that saved time

- Every training run copies the library into its own folder before it starts, so the code can change while it runs. This is why the exact version of each model could still be published.
- Every step writes a `DONE` file at the end; the next one waits for it.
- Anything larger than a test is started detached, logs to a file, and is watched by a monitor that raises an alarm when the GPU is idle, a log reports an error or a queue ends.
- Before big files were deleted, path, size, reason and the way to rebuild them were written down (`logs/storage/`).
