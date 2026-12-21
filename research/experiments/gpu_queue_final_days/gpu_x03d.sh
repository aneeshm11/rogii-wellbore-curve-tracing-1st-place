#!/usr/bin/env bash
# after the training of x03_s303: predictions of the 568 test-like wells it never saw (bw, pal, gray, rare layouts) first, in two streams; then the 332 ordinary ones; then the GPU check of the package
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "${GPU_END:-2026-12-20 18:30:00} UTC" +%s); PY=/workspace/env/bin/python
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
until grep -qE "=== done at step|EXCEPTION" $R/x03_s303/train.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 3; done; say "x03: $(tail -1 $R/x03_s303/train.log | cut -c1-110)"
C3=$(ls -1 $R/x03_s303/ema_*.pt | tail -1); $PY -I - "$C3" <<'PY'
import sys, json, subprocess, pandas as pd; sys.path.insert(0, "/workspace/rogii/work")
from lib import data
ids = set(pd.read_parquet("/workspace/scratch/gpu2/ex_b01_b05r.parquet").id.astype(str)); w = data.wells_table(); n = w.groupby(["W", "mode"]).size(); w = w[w.id.isin(ids)].copy(); w["fam"] = [int(n[(a, b)]) - 1 for a, b in zip(w.W, w["mode"])]; h = w["mode"].isin(["bw", "pal", "gray"]) | (w.fam <= 20); A, B = w[h].sort_values("H", ascending=False).id.tolist(), w[~h].sort_values("H", ascending=False).id.tolist(); print(len(A), "test-like,", len(B), "ordinary")
for tag, q in (("fx0", A[0::2]), ("fx1", A[1::2]), ("fx2", B)):
    c = {"ckpt": sys.argv[1], "wells": [[i, None, None] for i in q], "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30 if tag != "fx2" else 8, "keep_p": 0.05}
    print(subprocess.run(["/workspace/env/bin/python", "tools/mkrun.py", "predict", "x03_s303", tag, json.dumps(c)], capture_output=True, text=True).stdout.strip()[-80:])
PY
for h in 0 1; do nohup bash $L 2 "$TAG" $R/x03_s303/pred_fx$h.py > $X/qsub_x03_fx$h.out 2>&1 & sleep 15; say "submitted x03 fx$h"; done
until [ -e $R/x03_s303/pred_fx0/DONE ] && [ -e $R/x03_s303/pred_fx1/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 3; done; say "X03 DUMPS DONE"
nohup bash $L 2 "$TAG" $R/x03_s303/pred_fx2.py > $X/qsub_x03_fx2.out 2>&1 & sleep 15; say "submitted x03 fx2"; until [ -e $R/x03_s303/pred_fx2/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 5; done; say "x03 ordinary wells done"
nohup bash $L 2 "$TAG" $R/pkgcheck/run.py > $X/qsub_pkgcheck.out 2>&1 & until grep -q "CHECK DONE" /workspace/scratch/repro_run/gpu_check/check.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 10; done; say "package training check: $(grep -c ': ok' /workspace/scratch/repro_run/gpu_check/check.log) ok, $(grep -c FAILED /workspace/scratch/repro_run/gpu_check/check.log) failed"
rm -f $R/i03_s202/STOP; nohup bash $L 2 "$TAG" $R/i03_s202/run.py > $X/qsub_i03_b.out 2>&1 & say "started i03_s202"
