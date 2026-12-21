#!/usr/bin/env bash
# 12-20 00:25: GPU 2 plan: i03 paused -> x09_s301 (never saw b09-b11, 16k steps) -> its dumps of those 1,499 wells (two halves side by side) -> i03 resumed -> STOP at 16:30 UTC
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "2026-12-20 16:30:00 UTC" +%s); PY=/workspace/env/bin/python; E=x09_s301
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
until tail -3 $R/i03_s202/train.log | grep -q "=== done at step"; do sleep 3; done; say "i03 paused: $(tail -1 $R/i03_s202/train.log | cut -c1-60)"; sleep 5
nohup bash $L 2 "$TAG" $R/$E/run.py > $X/qsub_$E.out 2>&1 & say "submitted $E"
until grep -qE "=== done at step|EXCEPTION" $R/$E/train.log 2>/dev/null; do [ $(date +%s) -ge $END ] && break; sleep 20; done; say "$E: $(tail -1 $R/$E/train.log | cut -c1-110)"
CK=$(ls -1 $R/$E/ema_*.pt | tail -1); $PY -I - "$CK" <<'PY'
import sys, json, subprocess, pandas as pd
ids = sorted(pd.read_parquet("/workspace/scratch/gpu2/ex_b09_b11.parquet").id.astype(str))
for h in (0, 1):
    c = {"ckpt": sys.argv[1], "wells": [[w, None, None] for w in ids[h::2]], "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05, "dump_emb": True}
    print(subprocess.run(["/workspace/env/bin/python", "tools/mkrun.py", "predict", "x09_s301", f"fx{h}", json.dumps(c)], capture_output=True, text=True).stdout.strip()[-80:])
PY
for h in 0 1; do nohup bash $L 2 "$TAG" $R/$E/pred_fx$h.py > $X/qsub_${E}_$h.out 2>&1 & sleep 20; done; say "dumps submitted from $(basename $CK)"
until [ -e $R/$E/pred_fx0/DONE ] && [ -e $R/$E/pred_fx1/DONE ]; do [ $(date +%s) -ge $END ] && break; sleep 20; done; say "dumps done: $(tail -1 $R/$E/pred_fx0/predict.log | cut -c1-70) | $(tail -1 $R/$E/pred_fx1/predict.log | cut -c1-70)"
nxt=i03_s202; [ -s $X/NEXT_AFTER_X09 ] && nxt=$(cat $X/NEXT_AFTER_X09); rm -f $R/$nxt/STOP; nohup bash $L 2 "$TAG" $R/$nxt/run.py > $X/qsub_after_x09.out 2>&1 & say "started $nxt"
while [ $(date +%s) -lt $END ]; do sleep 60; done; say "16:30 UTC: stopping runs on GPU 2"; for r in i03_s202 i04_s203 $E $nxt; do touch $R/$r/STOP; done; say "GPU X09 DONE"
