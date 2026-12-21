#!/usr/bin/env bash
# version B of the pooled keep / drop model as soon as x06's candidate table is there: folds + all wells + test scores of the 11 members on GPU 2, then the third sibling model may start
cd /workspace/rogii/work; X=/workspace/scratch/fx; until grep -q "X06 TABLE DONE" $X/x06_short.out; do sleep 3; done
/workspace/env/bin/python -I $X/mkpool.py b '{"unseen": ["x09", "x06"]}' test; nohup bash /workspace/launch.sh 2 "gpu-host-2" /workspace/rogii/work/runs/gbst/b.py > /workspace/scratch/gpu2/qsub_b.out 2>&1 &
until grep -qE "POOL JOB DONE|FAILED" $X/pools/b.log 2>/dev/null && grep -qE "EMUX DONE|FAILED" $X/emux.log 2>/dev/null; do sleep 3; done; touch /workspace/scratch/gpu2/X03_GO; echo "$(date -u +%H:%M:%S) pooled model B and the replay are through: $(tail -1 $X/pools/b.log | cut -c1-80) | $(tail -1 $X/emux.log | cut -c1-80)"
