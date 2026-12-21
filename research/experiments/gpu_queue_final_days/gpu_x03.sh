#!/usr/bin/env bash
# 12-20 11:12: third sibling model (recipe of x06 / x09) without 900 test-like wells of b01-b05 -> predictions of those wells: further unseen wells for the pooled keep / drop model; the package check runs beside the start
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "${GPU_END:-2026-12-20 18:30:00} UTC" +%s); PY=/workspace/env/bin/python
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
$PY -I - <<'PY'
import json, subprocess
c = json.load(open("/workspace/rogii/work/runs/x06_s302/cfg.json")); [c.pop(k, None) for k in ("exp", "run_dir", "gpu_frac")]; c.update(seed=303, steps=9000, val_every=3000, exclude_ids="/workspace/scratch/gpu2/ex_b01_b05r.parquet")
print(subprocess.run(["/workspace/env/bin/python", "/workspace/rogii/work/tools/mkrun.py", "train", "x03_s303", json.dumps(c)], capture_output=True, text=True, cwd="/workspace/rogii/work").stdout.strip()[-160:])
PY
until [ -e $R/x06_s302/pred_fx0/DONE ] && [ -e $R/x06_s302/pred_fx1/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 4; done; say "x06 dumps done: $(tail -1 $R/x06_s302/pred_fx1/predict.log | cut -c1-70)"
until [ -e $X/X03_GO ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 3; done
nohup bash $L 2 "$TAG" $R/x03_s303/run.py > $X/qsub_x03.out 2>&1 & sleep 5; say "started x03_s303"
until grep -qE "=== done at step|EXCEPTION" $R/x03_s303/train.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 5; done; say "x03: $(tail -1 $R/x03_s303/train.log | cut -c1-110)"
C3=$(ls -1 $R/x03_s303/ema_*.pt | tail -1); $PY -I - "$C3" <<'PY'
import sys, json, subprocess, pandas as pd
ids = sorted(pd.read_parquet("/workspace/scratch/gpu2/ex_b01_b05r.parquet").id.astype(str))
for h in (0, 1):
    c = {"ckpt": sys.argv[1], "wells": [[w, None, None] for w in ids[h::2]], "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05}
    print(subprocess.run(["/workspace/env/bin/python", "tools/mkrun.py", "predict", "x03_s303", f"fx{h}", json.dumps(c)], capture_output=True, text=True).stdout.strip()[-80:])
PY
for h in 0 1; do nohup bash $L 2 "$TAG" $R/x03_s303/pred_fx$h.py > $X/qsub_x03_fx$h.out 2>&1 & sleep 20; say "submitted x03 fx$h"; done
until [ -e $R/x03_s303/pred_fx0/DONE ] && [ -e $R/x03_s303/pred_fx1/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 5; done; say "X03 DUMPS DONE"
