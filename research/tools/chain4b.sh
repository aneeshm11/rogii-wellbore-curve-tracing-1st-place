# GPU 4 queue (second half of the day): c02_st dumps -> dry run of the final with c03_long's step-16000 EMA -> c03_long final held-out dump
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-4"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { until [ -e "$1" ] || { [ -n "${2:-}" ] && grep -q -E "EXCEPTION|STOP:" "$2" 2>/dev/null; }; do sleep 10; done; [ -e "$1" ]; }
BIG=$((4*1664*1728))
dump() {   # exp, tag, ckpt, wells-json
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$3\",\"wells\":$4,\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
  bash $L 4 "$T" "$J" < /dev/null; if wait_file $R/$1/pred_$2/DONE $R/$1/pred_$2/predict.log; then say "$1 $2 dumps done"; else say "$1 $2 inference FAILED"; return 1; fi
  sleep 15
}
until grep -q -E "=== done at step|EXCEPTION" $R/c02_st/train.log 2>/dev/null; do sleep 20; done
if grep -q "=== done at step" $R/c02_st/train.log; then
  say "c02_st finished"; cp $R/c02_st/last.pt $R/c02_st/final.pt.tmp && mv $R/c02_st/final.pt.tmp $R/c02_st/final.pt; sleep 30
  dump c02_st fvall $R/c02_st/final.pt '"val_all"' && dump c02_st ftest $R/c02_st/final.pt '"test"'
else
  say "c02_st FAILED: $(grep -A4 EXCEPTION $R/c02_st/train.log | tail -1 | cut -c1-160)"
fi
# dry run / fallback for the last submission: the long continuation's EMA at step 16000
until [ -e $R/c03_long/ema_016000.pt ] || grep -q -E "=== done at step|EXCEPTION" $R/c03_long/train.log; do sleep 15; done
if [ -e $R/c03_long/ema_016000.pt ] && ! grep -q -E "=== done at step" $R/c03_long/train.log; then
  sleep 10; dump c03_long e16vall $R/c03_long/ema_016000.pt '"val_all"' && dump c03_long e16test $R/c03_long/ema_016000.pt '"test"'
fi
# final model: held-out dump here, test dump on GPU 3
until [ -e $R/c03_long/final.pt ] || grep -q EXCEPTION $R/c03_long/train.log 2>/dev/null; do sleep 10; done
if [ -e $R/c03_long/final.pt ]; then sleep 15; dump c03_long fvall $R/c03_long/final.pt '"val_all"'; fi
say "chain finished"
