#!/usr/bin/env bash
# 12-19 23:40: GPU 2 until 16:30 UTC 12-20: single-copy run of d10t WITH row confidences (31 repeated-track wells) -> resume i03_s202 (26.5k steps left) ->
# its dumps + single pipeline s60s_i03 -> i04_s203 as filler; 16:30 UTC: STOP files.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "2026-12-20 16:30:00 UTC" +%s)
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
until { [ -e $R/d11h/pred_rvall/DONE ] || grep -q "STOP:" $R/d11h/pred_rvall/predict.log; } && { [ -e $R/d11h/pred_rtest/DONE ] || grep -q "STOP:" $R/d11h/pred_rtest/predict.log; }; do sleep 3; done; say "confidence runs of d11h stopped"; sleep 5
nohup bash $L 2 "$TAG" $R/d10t/pred_fmq.py > $X/qsub_fmq.out 2>&1 & say "submitted the single-copy run with confidences"
n=0; until [ -e $R/d10t/pred_fmq/DONE ]; do sleep 5; n=$((n+1)); [ $n -gt 240 ] && { say "single-copy run slow or failed: $(tail -1 $R/d10t/pred_fmq/predict.log | cut -c1-120)"; break; }; done; say "single-copy run: $(tail -1 $R/d10t/pred_fmq/predict.log | cut -c1-100)"
rm -f $R/i03_s202/STOP; nohup bash $L 2 "$TAG" $R/i03_s202/run.py > $X/qsub_i03b.out 2>&1 & say "i03_s202 resumed"
sleep 120; until tail -400 $R/i03_s202/train.log | grep -q "=== done at step 30000"; do [ $(date +%s) -ge $END ] && break; tail -3 $R/i03_s202/train.log | grep -qE "EXCEPTION|Traceback" && { say "i03 FAILED: $(tail -2 $R/i03_s202/train.log | cut -c1-160)"; break; }; sleep 30; done
if [ $(date +%s) -lt $END ] && tail -400 $R/i03_s202/train.log | grep -q "=== done at step 30000"; then
  say "i03 finished"; bash $X/member_chain.sh i03_s202 s60s_i03 >> $X/chain_i03_s202.log 2>&1 & until [ -e $X/DUMPS_DONE_i03_s202 ] || [ $(date +%s) -ge $END ]; do sleep 20; done; say "i03 dumps done"
  nxt=i04_s203; [ -s $X/NEXT_AFTER_i03 ] && nxt=$(cat $X/NEXT_AFTER_i03); [ "$nxt" != none ] && { nohup bash $L 2 "$TAG" $R/$nxt/run.py > $X/qsub_$nxt.out 2>&1 & say "started $nxt"; }
fi
while [ $(date +%s) -lt $END ]; do sleep 60; done; say "16:30 UTC: stopping runs on GPU 2"; for r in i03_s202 i04_s203 i05_s204; do touch $R/$r/STOP; done; say "GPU TAIL DONE"
