#!/usr/bin/env bash
# CPU-only jobs, pinned to <= 10 cores.
#   bash cpu.sh <ncores> script.py [args...]          # foreground
#   LOG=/path/to.log bash cpu.sh <ncores> script.py   # stdout/stderr -> LOG
# The script path travels in the environment (never in the command line).
set -uo pipefail
N=${1:?usage: cpu.sh <ncores> script.py [args...]}
S=$(readlink -f "${2:?script}")
shift 2
[ "$N" -gt 10 ] && N=10
export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N VECLIB_MAXIMUM_THREADS=$N NUMBA_NUM_THREADS=$N
export TMPDIR=/workspace/scratch
export CUDA_VISIBLE_DEVICES=""      # CPU launcher: GPUs are hidden, so nothing here can open a CUDA context by accident
export PYTHONPATH=/workspace/rogii/work
unset PYTHONSTARTUP
export PYTHONUNBUFFERED=1
export QS="$S" QN_CORES="$N"
QARGS=""
for a in "$@"; do QARGS+="$a"$'\x1f'; done
export QARGS
BOOT='import os,sys,runpy
try:
    import setproctitle; setproctitle.setproctitle("rogii-cpu")
except Exception: pass
sys.argv=["job"]+[a for a in os.environ.get("QARGS","").split("\x1f") if a]
from lib import guard
guard.limit_cpu(int(os.environ["QN_CORES"]))
runpy.run_path(os.environ["QS"], run_name="__main__")'
if [ -n "${LOG:-}" ]; then
  exec /workspace/env/bin/python -c "$BOOT" >>"$LOG" 2>&1
else
  exec /workspace/env/bin/python -c "$BOOT"
fi
