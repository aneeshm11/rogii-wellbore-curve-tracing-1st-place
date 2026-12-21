#!/usr/bin/env bash
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace TMPDIR=/workspace/scratch/kaggle_upload_tmp
K=/workspace/env/bin/kaggle; U=/workspace/rogii/repro/upload
for s in rogii-curve-code rogii-curve-code rogii-curve-artifacts; do
  echo "$(date -u '+%H:%M:%S') start $s"
  ionice -c3 nice -n19 $K datasets create -p $U/$s -r zip -t -q
  echo "$(date -u '+%H:%M:%S') exit $? for $s"
done
echo "$(date -u '+%H:%M:%S') UPLOADS DONE"
