#!/usr/bin/env bash
set -uo pipefail
T=/workspace/scratch/repro_run/final_s96
mkdir -p $T
cd $T
export RG_DATA=/workspace/rogii/data RG_CODE=/workspace/rogii/repro/final_s96/code RG_ART=/workspace/rogii/repro/artifacts_s92
export RG_PREP=/workspace/rogii/repro/artifacts_s92/prep RG_WORK=$T/work RG_TMP=$T/tmp RG_OUT=$T/out RG_PYTHON=/workspace/env/bin/python
export RG_CORE_REG=/workspace/scratch/core_claims PYTHONPATH=/workspace/scratch/repro_tools/mask TMPDIR=/workspace/scratch OMP_NUM_THREADS=2
exec /workspace/env/bin/python /workspace/scratch/repro_tools/run_build_only.py /workspace/rogii/repro/final_s96/rogii_final_s96.ipynb "$@"
