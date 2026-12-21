# GPU 3 queue: when c01_r3 is final, pause the ConvNeXt-B run (resumable from its last.pt) and train the long plain
# continuation c03_long of the best model there; then its held-out and test dumps for the last submission of the day
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-3"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { until [ -e "$1" ] || { [ -n "${2:-}" ] && grep -q -E "EXCEPTION|STOP:" "$2" 2>/dev/null; }; do sleep 10; done; [ -e "$1" ]; }
BIG=$((4*1664*1728))
dump() {
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$3\",\"wells\":$4,\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.002}")
  bash $L 3 "$T" "$J"; if wait_file $R/$1/pred_$2/DONE $R/$1/pred_$2/predict.log; then say "$1 $2 dumps done"; else say "$1 $2 inference FAILED"; return 1; fi
  sleep 20
}
until grep -q -E "=== done at step 24000|EXCEPTION" $R/c01_r3/train.log; do sleep 10; done
if ! grep -q "=== done at step 24000" $R/c01_r3/train.log; then say "c01_r3 FAILED - queue stops, ConvNeXt-B keeps training"; exit 1; fi
touch $R/e01_cnb/STOP; say "asked e01_cnb to stop"
for i in $(seq 1 60); do grep -q "=== done at step" $R/e01_cnb/train.log && break; sleep 5; done
say "e01_cnb: $(grep -E '=== done|STOP' $R/e01_cnb/train.log | tail -1 | cut -c1-100)"
until [ -e $R/c01_r3/final.pt ]; do sleep 5; done; sleep 20
J=$($P tools/mkrun.py train c03_long "{\"backbone\":\"convnext_small\",\"steps\":22000,\"lr\":1.5e-4,\"warmup\":300,\"workers\":6,\"val_every\":2000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":6,\"crop_h\":1024,\"px_budget\":$((9*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/c01_r3/final.pt\"}")
bash $L 3 "$T" "$J"; until grep -q -E "=== done at step|EXCEPTION" $R/c03_long/train.log 2>/dev/null; do sleep 20; done
if ! grep -q "=== done at step" $R/c03_long/train.log; then say "c03_long FAILED: $(grep -A4 EXCEPTION $R/c03_long/train.log | tail -1 | cut -c1-160)"; exit 1; fi
say "c03_long finished"; cp $R/c03_long/last.pt $R/c03_long/final.pt.tmp && mv $R/c03_long/final.pt.tmp $R/c03_long/final.pt; sleep 30
dump c03_long fvall $R/c03_long/final.pt '"val_all"' || exit 1
dump c03_long ftest $R/c03_long/final.pt '"test"' || exit 1
say "chain finished"
