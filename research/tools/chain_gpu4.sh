# GPU 4 queue: c01_r3 final dumps (held-out, test, training-well sample) -> self-training continuation c02_st -> its dumps
#              -> training-well dump of the long continuation c03_long (which trains on GPU 3) for the last submission
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-4"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { until [ -e "$1" ] || { [ -n "${2:-}" ] && grep -q -E "EXCEPTION|STOP:" "$2" 2>/dev/null; }; do sleep 10; done; [ -e "$1" ]; }
BIG=$((4*1664*1728))
dump() {   # exp, tag, ckpt, wells-json
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$3\",\"wells\":$4,\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.002}")
  bash $L 4 "$T" "$J"; if wait_file $R/$1/pred_$2/DONE $R/$1/pred_$2/predict.log; then say "$1 $2 dumps done"; else say "$1 $2 inference FAILED"; return 1; fi
  sleep 20
}
until grep -q -E "=== done at step 24000|EXCEPTION" $R/c01_r3/train.log; do sleep 15; done
if ! grep -q "=== done at step 24000" $R/c01_r3/train.log; then say "c01_r3 FAILED - queue stops"; exit 1; fi
say "c01_r3 finished"; cp $R/c01_r3/last.pt $R/c01_r3/final.pt.tmp && mv $R/c01_r3/final.pt.tmp $R/c01_r3/final.pt
sleep 30
dump c01_r3 fvall $R/c01_r3/final.pt '"val_all"' || exit 1
dump c01_r3 ftest $R/c01_r3/final.pt '"test"' || exit 1
dump c01_r3 ftr $R/c01_r3/final.pt "$(cat /workspace/scratch/s2_train_wells.json)" || exit 1
# self-training continuation: pseudo-annotated held-out (out-of-fold) + test wells join the training set
J=$($P tools/mkrun.py train c02_st "{\"backbone\":\"convnext_small\",\"steps\":8000,\"lr\":1e-4,\"warmup\":300,\"workers\":6,\"val_every\":2000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":5,\"crop_h\":1024,\"px_budget\":$((9*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/c01_r3/final.pt\",\"pseudo\":\"/workspace/rogii/work/pseudo/current\"}")
bash $L 4 "$T" "$J"; until grep -q -E "=== done at step|EXCEPTION" $R/c02_st/train.log 2>/dev/null; do sleep 20; done
if grep -q "=== done at step" $R/c02_st/train.log; then
  say "c02_st finished"; cp $R/c02_st/last.pt $R/c02_st/final.pt.tmp && mv $R/c02_st/final.pt.tmp $R/c02_st/final.pt; sleep 30
  dump c02_st fvall $R/c02_st/final.pt '"val_all"' && dump c02_st ftest $R/c02_st/final.pt '"test"' && dump c02_st ftr $R/c02_st/final.pt "$(cat /workspace/scratch/s2_train_wells.json)"
else
  say "c02_st FAILED: $(grep -A4 EXCEPTION $R/c02_st/train.log | tail -1 | cut -c1-160)"
fi
# the long continuation trains on GPU 3; its training-well dump runs here while GPU 3 does held-out + test
until [ -e $R/c03_long/final.pt ] || grep -q EXCEPTION $R/c03_long/train.log 2>/dev/null; do sleep 15; done
if [ -e $R/c03_long/final.pt ]; then sleep 20; dump c03_long ftr $R/c03_long/final.pt "$(cat /workspace/scratch/s2_train_wells.json)"; fi
say "chain finished"
