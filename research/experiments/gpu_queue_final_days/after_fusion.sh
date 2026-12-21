#!/usr/bin/env bash
# 12-19: once the plain-weight fusions with i02 are scored, score the cross-family rules on the same merge and print paired summaries.
set -uo pipefail
W=/workspace/rogii/work; cd $W; X=/workspace/scratch/gpu2
until grep -q "STROKE FRAME s61_bw3" $X/after_i02.log 2>/dev/null; do sleep 30; done
bash $X/xfuse_eval.sh s60_w6 6 2,2,2,2,2,2 "p25 p35 p50 q35b50 up35 dn35" > $X/xfuse_s60.out 2>&1
/workspace/env/bin/python -I $X/paired.py PM_K35 PM_s60_w2 PM_s60_w6 PM_s60_w12 BW_s61_bw1 BW_s61_bw3 X_s60_w6_p25 X_s60_w6_p35 X_s60_w6_p50 X_s60_w6_q35b50 X_s60_w6_up35 X_s60_w6_dn35 2>&1 | grep -v -i warn > $X/paired_i02.txt
echo "$(date -u +%H:%M:%S) AFTER FUSION DONE" >> $X/paired_i02.txt
