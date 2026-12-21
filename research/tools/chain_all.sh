# All-data members (the held-out part b12 joins the training set, drawn 3x as often) on one GPU:
#   c09_all = c03_long + 3,000 steps, lr 6e-5, + pseudo-labelled test wells (the c05_st recipe)  -> test dump
#   c10_all = c03_long + 3,000 steps, lr 6e-5, labelled wells only                                -> test dump
#   then b12 dumps of both (in-sample: a sanity check that the labels were used, not a validation)
# env: GPU
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728)); STEPS=3000
COMMON="\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":6e-5,\"warmup\":150,\"workers\":6,\"val_every\":0,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"crop_h\":1024,\"px_budget\":$((9*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/c03_long/final.pt\",\"val_part\":null,\"boost_part\":{\"b12\":3}"
train() {   # name, extra json
  local E=$1
  J=$($P tools/mkrun.py train $E "{$COMMON$2}")
  echo "$(date -u +%H:%M:%S) --- launch" >> $R/$E/train.log
  bash $L $GPU "$T" "$J" < /dev/null; say "$E training launched on GPU $GPU"
  while true; do
    last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$E/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
    case "$last" in
      *"=== done at step $STEPS,"*) break;;
      *EXCEPTION*) say "$E FAILED: $(grep -A8 EXCEPTION $R/$E/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; exit 1;;
      *"=== done at step"*) say "$E was stopped early - queue ends"; exit 1;;
    esac
    sleep 15
  done
  say "$E finished ($(grep -c OOM $R/$E/train.log) OOM skips)"; cp $R/$E/last.pt $R/$E/final.pt.tmp && mv $R/$E/final.pt.tmp $R/$E/final.pt; sleep 15
}
dump() {    # run, name, wells
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$R/$1/final.pt\",\"wells\":\"$3\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
  bash $L $GPU "$T" "$J" < /dev/null
  until [ -e $R/$1/pred_$2/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$1/pred_$2/predict.log 2>/dev/null; do sleep 10; done
  say "$1 $2: $(ls $R/$1/pred_$2/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
}
train c09_all ",\"seed\":8,\"pseudo\":\"/workspace/rogii/work/pseudo/s06_carve_test\",\"pseudo_min_clean\":0.2"
dump c09_all ftest test
train c10_all ",\"seed\":11"
dump c10_all ftest test
dump c09_all fvall val_all
dump c10_all fvall val_all
say "CHAIN ALL FINISHED"
