#!/usr/bin/env bash
# 12-20: second model family (i02, x09, x06): after the training of x06: predictions of x09 and x06 on b12 and on the test, then x06 on the wells it never saw, then the training check of the package, then i03 as filler
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"; END=$(date -d "${GPU_END:-2026-12-20 16:30:00} UTC" +%s); PY=/workspace/env/bin/python
say() { echo "$(date -u '+%m-%d %H:%M:%S') $*"; }
mk() { $PY tools/mkrun.py predict "$1" "$2" "$3" 2>&1 | tail -1 | cut -c1-110; }
go() { nohup bash $L 2 "$TAG" $R/$1/pred_$2.py > $X/qsub_$1_$2.out 2>&1 & sleep 20; say "submitted $1 $2"; }
wt() { until [ -e $R/$1/pred_$2/DONE ]; do [ $(date +%s) -ge $END ] && exit 0; sleep 15; done; say "$1 $2: $(tail -1 $R/$1/pred_$2/predict.log | cut -c1-70)"; }
until grep -qE "=== done at step|EXCEPTION" $R/x06_s302/train.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 10; done; say "x06: $(tail -1 $R/x06_s302/train.log | cut -c1-110)"
C9=$R/x09_s301/ema_016000.pt; C6=$(ls -1 $R/x06_s302/ema_*.pt | tail -1); B='"px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05'
mk x09_s301 fvall "{\"ckpt\": \"$C9\", \"wells\": \"val_all\", $B}"; mk x09_s301 ftest "{\"ckpt\": \"$C9\", \"wells\": \"test\", $B}"; mk x06_s302 fvall "{\"ckpt\": \"$C6\", \"wells\": \"val_all\", $B}"; mk x06_s302 ftest "{\"ckpt\": \"$C6\", \"wells\": \"test\", $B}"
$PY -I - "$C6" <<'PY'
import sys, json, subprocess, pandas as pd
ids = sorted(pd.read_parquet("/workspace/scratch/gpu2/ex_b06_b08.parquet").id.astype(str))
for h in (0, 1):
    c = {"ckpt": sys.argv[1], "wells": [[w, None, None] for w in ids[h::2]], "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05}
    print(subprocess.run(["/workspace/env/bin/python", "tools/mkrun.py", "predict", "x06_s302", f"fx{h}", json.dumps(c)], capture_output=True, text=True).stdout.strip()[-80:])
PY
go x09_s301 fvall; go x09_s301 ftest; wt x09_s301 fvall; go x06_s302 fvall; wt x06_s302 fvall; go x06_s302 fx0; wt x09_s301 ftest; go x06_s302 ftest; wt x06_s302 fx0; go x06_s302 fx1; wt x06_s302 ftest; wt x06_s302 fx1; say "FAMILY DUMPS DONE"
nohup bash $L 2 "$TAG" $R/pkgcheck/run.py > $X/qsub_pkgcheck.out 2>&1 &
until grep -q "CHECK DONE" /workspace/scratch/repro_run/gpu_check/check.log 2>/dev/null; do [ $(date +%s) -ge $END ] && exit 0; sleep 20; done; say "package training check: $(grep -c ': ok' /workspace/scratch/repro_run/gpu_check/check.log) ok, $(grep -c FAILED /workspace/scratch/repro_run/gpu_check/check.log) failed"
rm -f $R/i03_s202/STOP; nohup bash $L 2 "$TAG" $R/i03_s202/run.py > $X/qsub_after_fam.out 2>&1 &
say "started i03_s202"; sleep 5; say "GPU FAM DONE"
