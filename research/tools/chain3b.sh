# GPU 3 queue: when the long continuation is done -> final.pt -> its test dump (the held-out dump runs on GPU 4)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-3"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { until [ -e "$1" ] || { [ -n "${2:-}" ] && grep -q -E "EXCEPTION|STOP:" "$2" 2>/dev/null; }; do sleep 10; done; [ -e "$1" ]; }
BIG=$((4*1664*1728))
until grep -q -E "=== done at step|EXCEPTION" $R/c03_long/train.log 2>/dev/null; do sleep 15; done
if ! grep -q "=== done at step" $R/c03_long/train.log; then say "c03_long FAILED: $(grep -A4 EXCEPTION $R/c03_long/train.log | tail -1 | cut -c1-160)"; exit 1; fi
say "c03_long finished: $(grep '=== done' $R/c03_long/train.log | tail -1 | cut -c1-60)"; cp $R/c03_long/last.pt $R/c03_long/final.pt.tmp && mv $R/c03_long/final.pt.tmp $R/c03_long/final.pt; sleep 30
J=$($P tools/mkrun.py predict c03_long ftest "{\"ckpt\":\"$R/c03_long/final.pt\",\"wells\":\"test\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
bash $L 3 "$T" "$J" < /dev/null; if wait_file $R/c03_long/pred_ftest/DONE $R/c03_long/pred_ftest/predict.log; then say "c03_long ftest dumps done"; else say "c03_long ftest inference FAILED"; fi
say "chain finished"
