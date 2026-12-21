#!/usr/bin/env bash
# bash /workspace/scratch/ocr/smoke.sh   (CPU, 8 cores, about two minutes)
export TMPDIR=/workspace/scratch CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
cd /workspace/scratch/ocr && taskset -c 30-37 /workspace/env/bin/python smoke.py 2>&1 | grep -v -i "warn\|deprecat"
