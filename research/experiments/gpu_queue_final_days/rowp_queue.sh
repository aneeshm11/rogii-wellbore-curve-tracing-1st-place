#!/usr/bin/env bash
# 12-19 21:25: per-row confidences (dump_emb -> rowp/, dump_thr -> thr/) of the six production members, held-out + test side by side per member;
# afterwards the paused training i03_s202 is resumed (unless NEXT_AFTER_ROWP names another run or "none"); 16:30 UTC 12-20: everything stops.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
END=$(date -d "2026-12-20 16:30:00 UTC" +%s)
for m in d10t d12t d11h d10x g31t e22t; do
  for t in rvall rtest; do
    if [ ! -e $R/$m/pred_$t/DONE ]; then nohup bash $L 2 "$TAG" $R/$m/pred_$t.py > $X/qsub_${m}_$t.out 2>&1 & say "submitted $m $t"; sleep 15; fi
  done
  until [ -e $R/$m/pred_rvall/DONE ] && [ -e $R/$m/pred_rtest/DONE ]; do
    [ $(date +%s) -ge $END ] && { say "16:30 reached during $m"; exit 0; }
    if grep -qE "EXCEPTION|Traceback" $R/$m/pred_rvall/predict.log $R/$m/pred_rtest/predict.log 2>/dev/null; then say "FAILED $m: $(grep -hE 'EXCEPTION|Traceback' $R/$m/pred_r*/predict.log | tail -1 | cut -c1-160)"; break; fi
    sleep 15
  done
  say "$m: val $(tail -1 $R/$m/pred_rvall/predict.log | cut -c1-70) | test $(tail -1 $R/$m/pred_rtest/predict.log | cut -c1-70)"
done
nxt=i03_s202; [ -s $X/NEXT_AFTER_ROWP ] && nxt=$(cat $X/NEXT_AFTER_ROWP)
if [ "$nxt" != "none" ]; then rm -f $R/$nxt/STOP; nohup bash $L 2 "$TAG" $R/$nxt/run.py > $X/qsub_resume_$nxt.out 2>&1 & say "started / resumed $nxt"; fi
while [ $(date +%s) -lt $END ]; do sleep 60; done
say "16:30 UTC reached: stopping runs on GPU 2"; for r in i03_s202 i04_s203 i05_s204 $nxt; do [ -d $R/$r ] && touch $R/$r/STOP; done
say "ROWP QUEUE DONE"
