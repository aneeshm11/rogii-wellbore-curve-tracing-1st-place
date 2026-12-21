#!/usr/bin/env bash
# 12-19: keeps GPU 2 busy until 12-20 16:30 UTC. Sequence after i03_s202 (started by next_i03.sh):
#   i03 ends -> dumps + pipeline s60s_i03 -> i04_s203 (24k steps) -> dumps + pipeline s60s_i04 -> i05_s204 (filler, 30k) -> stop.
# Files in this folder change the plan without touching the script: NEXT_AFTER_i03 / NEXT_AFTER_i04 (a run name to start instead).
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
END=$(date -d "2026-12-20 16:30:00 UTC" +%s)
ended() { grep -qE "=== done at step|EXCEPTION" $R/$1/train.log 2>/dev/null; }
start() { nohup bash $L 2 "$TAG" $R/$1/run.py > $X/qsub_$1.out 2>&1 & say "submitted $1"; }
wait_run() { until ended $1; do [ $(date +%s) -ge $END ] && return 1; sleep 30; done; say "$1: $(tail -1 $R/$1/train.log | cut -c1-110)"; }
seq_after() {  # <finished run> <pipeline name> <default next run>
  bash $X/member_chain.sh $1 $2 >> $X/chain_$1.log 2>&1 &
  until [ -e $X/DUMPS_DONE_$1 ]; do [ $(date +%s) -ge $END ] && return 1; sleep 20; done
  nxt=$3; [ -s $X/NEXT_AFTER_$1 ] && nxt=$(cat $X/NEXT_AFTER_$1)
  [ "$nxt" = "none" ] && { say "no next run after $1"; return 0; }
  sleep 20; start $nxt
}
until [ -e $R/i03_s202/train.log ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 30; done
wait_run i03_s202 && seq_after i03_s202 s60s_i03 i04_s203
until [ -e $R/i04_s203/train.log ] || [ $(date +%s) -ge $END ]; do sleep 30; done
wait_run i04_s203 && seq_after i04_s203 s60s_i04 i05_s204
while [ $(date +%s) -lt $END ]; do sleep 60; done
say "16:30 UTC reached: stopping runs on GPU 2"
for r in i03_s202 i04_s203 i05_s204; do [ -d $R/$r ] && ! ended $r && touch $R/$r/STOP; done
say "DRIVER2 DONE"
