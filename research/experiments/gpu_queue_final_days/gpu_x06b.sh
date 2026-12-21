#!/usr/bin/env bash
# 12-20: after the training of x06_s302 (never saw b06-b08; started by gpu_x09.sh through NEXT_AFTER_X09): its dumps of those wells, then i03 resumes so that the card stays busy until 16:30 UTC
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "2026-12-20 16:30:00 UTC" +%s); PY=/workspace/env/bin/python; E=x06_s302
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
until grep -qE "=== done at step|EXCEPTION" $R/$E/train.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 20; done; say "$E: $(tail -1 $R/$E/train.log | cut -c1-110)"
CK=$(ls -1 $R/$E/ema_*.pt | tail -1); $PY -I - "$CK" <<'PY'
import sys, json, subprocess, pandas as pd
ids = sorted(pd.read_parquet("/workspace/scratch/gpu2/ex_b06_b08.parquet").id.astype(str))
for h in (0, 1):
    c = {"ckpt": sys.argv[1], "wells": [[w, None, None] for w in ids[h::2]], "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05, "dump_emb": True}
    print(subprocess.run(["/workspace/env/bin/python", "tools/mkrun.py", "predict", "x06_s302", f"fx{h}", json.dumps(c)], capture_output=True, text=True).stdout.strip()[-80:])
PY
for h in 0 1; do nohup bash $L 2 "$TAG" $R/$E/pred_fx$h.py > $X/qsub_${E}_$h.out 2>&1 & sleep 20; done; say "dumps submitted from $(basename $CK)"
until [ -e $R/$E/pred_fx0/DONE ] && [ -e $R/$E/pred_fx1/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 20; done; say "dumps done: $(tail -1 $R/$E/pred_fx0/predict.log | cut -c1-70) | $(tail -1 $R/$E/pred_fx1/predict.log | cut -c1-70)"
nohup bash $L 2 "$TAG" $R/pkgcheck/run.py > $X/qsub_pkgcheck.out 2>&1 &
until grep -q "CHECK DONE" /workspace/scratch/repro_run/gpu_check/check.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 20; done; say "package training check: $(grep -c ": ok" /workspace/scratch/repro_run/gpu_check/check.log) ok, $(grep -c FAILED /workspace/scratch/repro_run/gpu_check/check.log) failed"
rm -f $R/i03_s202/STOP; nohup bash $L 2 "$TAG" $R/i03_s202/run.py > $X/qsub_after_x06.out 2>&1 &
say "started i03_s202"; sleep 5; say "GPU X06 DONE"
