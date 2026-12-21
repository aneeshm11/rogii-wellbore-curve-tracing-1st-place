#!/usr/bin/env bash
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace TMPDIR=/workspace/scratch/kaggle_upload_tmp
K=/workspace/env/bin/kaggle; U=/workspace/rogii/repro/upload
echo "$(date -u '+%H:%M:%S') start rogii-curve-artifacts"
ionice -c3 nice -n19 $K datasets create -p $U/rogii-curve-artifacts -r zip -t -q
echo "$(date -u '+%H:%M:%S') exit $? for rogii-curve-artifacts"
echo "$(date -u '+%H:%M:%S') UPLOADS DONE"
