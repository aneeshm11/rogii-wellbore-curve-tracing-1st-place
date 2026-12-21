#!/usr/bin/env bash
export RG_WORK=/workspace/scratch/repro_run/prep_test/work RG_CODE=/workspace/scratch/publish/git/repo/solution/code RG_TMP=/workspace/scratch/repro_run/prep_test/tmp RG_DATA=/workspace/rogii/data TMPDIR=/workspace/scratch/repro_run/prep_test/tmp OMP_NUM_THREADS=1 PYTHONPATH=/workspace/scratch/publish/git/repo/solution/code; mkdir -p $RG_TMP
cd $RG_CODE; time taskset -c $(/workspace/env/bin/python -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0))[-10:])))") /workspace/scratch/publish/venv/bin/python prep/agree.py; echo "AGREE DONE"
