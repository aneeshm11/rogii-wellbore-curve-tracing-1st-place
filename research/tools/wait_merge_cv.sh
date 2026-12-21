#!/usr/bin/env bash
# wait for every dump folder in MV to be complete (DONE), then run tools/merge_cv.sh with the same environment
for d in $MV; do until [ -e $d/DONE ]; do sleep 20; done; done
exec bash /workspace/rogii/work/tools/merge_cv.sh
