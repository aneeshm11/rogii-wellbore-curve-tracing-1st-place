#!/usr/bin/env bash
set -uo pipefail
T=/workspace/scratch/repro_run/final_s91_try
mkdir -p $T
cd $T
export RG_DATA=/workspace/rogii/data RG_CODE=/workspace/rogii/repro/final_s91_try/code RG_ART=/workspace/rogii/repro/artifacts_s90
export RG_PREP=/workspace/rogii/repro/artifacts_s90/prep RG_WORK=$T/work RG_TMP=$T/tmp RG_OUT=$T/out RG_PYTHON=/workspace/env/bin/python
export PYTHONPATH=/workspace/scratch/repro_tools/mask TMPDIR=/workspace/scratch OMP_NUM_THREADS=2
export SKIP="${SKIP:-}"; exec /workspace/env/bin/python /workspace/scratch/repro_tools/run_nb.py /workspace/rogii/repro/final_s91_try/rogii_final_s91_try.ipynb "$@"
