#!/usr/bin/env bash
# Runs a package end to end.
#   bash reproduce/run.sh <package folder> <competition data> <artifacts> <run folder> [first cell] [last cell] [RUN_PREP=True] [RUN_DUMPS=True] [RUN_TRAIN=True]
# example: bash reproduce/run.sh solution /data/rogii /data/rogii_artifacts /data/run_final RUN_PREP=True
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PKG=$(cd "$1" && pwd); DATA=$(cd "$2" && pwd); ART=$(cd "$3" && pwd); mkdir -p "$4"; RUN=$(cd "$4" && pwd); shift 4
export RG_CODE=$PKG/code RG_DATA=$DATA RG_ART=$ART RG_PREP=${RG_PREP:-$RUN/work} RG_WORK=$RUN/work RG_TMP=$RUN/tmp RG_OUT=$RUN/out RG_PYTHON=${RG_PYTHON:-$(command -v python)} RG_CORE_REG=$RUN/core_claims
mkdir -p "$RG_WORK" "$RG_TMP" "$RG_OUT"; export TMPDIR=$RG_TMP OMP_NUM_THREADS=2; cd "$RUN"
exec "$RG_PYTHON" "$HERE/run_notebook.py" "$(ls "$PKG"/*.ipynb | head -1)" "$@"
