# GPU 0, between the first fold model's dumps and the second fold model (which waits on runs/HOLD_x02_f1):
#   1. c05_st = c03_long + 3,000 steps with third-generation pseudo-labels ("clean tracks": 1,391 usable wells instead of
#      1,065, hard / unfamiliar test wells included) -> b12 dump -> test dump
#   2. c06_mp = c03_long + 3,000 steps with mask-piloted queries -> b12 dump   (identity swapping inside bundles)
# At the end the hold on the second fold model is released unless runs/KEEP_HOLD exists.
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728)); STEPS=3000
until [ -e $R/x01_f0/pred_ftest/DONE ]; do sleep 10; done; sleep 10
train() {  # <exp> <cfg json>
  J=$($P tools/mkrun.py train $1 "$2"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/$1/train.log
  bash $L 0 "$T" "$J" < /dev/null; say "$1 training launched"
  while true; do
    last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$1/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
    case "$last" in
      *"=== done at step $STEPS,"*) say "$1 finished ($(grep -c OOM $R/$1/train.log) OOM skips)"; cp $R/$1/last.pt $R/$1/final.pt.tmp && mv $R/$1/final.pt.tmp $R/$1/final.pt; sleep 15; return 0;;
      *EXCEPTION*) say "$1 FAILED: $(grep -A8 EXCEPTION $R/$1/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; return 1;;
      *"=== done at step"*) say "$1 was stopped early"; return 1;;
    esac
    sleep 15
  done
}
predict() {  # <exp> <tag> <wells> [extra]
  [ -e $R/HOLD_$1_$2 ] && { say "$1 $2 held"; while [ -e $R/HOLD_$1_$2 ]; do sleep 20; done; }
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$R/$1/final.pt\",\"wells\":\"$3\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true${4:-}}")
  bash $L 0 "$T" "$J" < /dev/null
  until [ -e $R/$1/pred_$2/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$1/pred_$2/predict.log 2>/dev/null; do sleep 10; done
  say "$1 $2: $(ls $R/$1/pred_$2/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
}
COMMON="\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"warmup\":150,\"workers\":6,\"val_every\":1000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"crop_h\":1024,\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/c03_long/final.pt\""
if train c05_st "{$COMMON,\"lr\":6e-5,\"seed\":8,\"px_budget\":$((9*1024*1728)),\"pseudo\":\"/workspace/rogii/work/pseudo/s06_carve\",\"pseudo_min_clean\":0.2}"; then
  predict c05_st fvall val_all ',"dump_thr":[0.3,0.4,0.6,0.7]'
  predict c05_st ftest test ',"dump_thr":[0.3,0.4,0.6,0.7]'
fi
if train c06_mp "{$COMMON,\"lr\":1e-4,\"seed\":31,\"px_budget\":$((7*1024*1728)),\"mp_k\":12,\"w_mp\":1.0}"; then
  predict c06_mp fvall val_all
fi
[ -e $R/KEEP_HOLD ] || { rm -f $R/HOLD_x02_f1; say "hold on x02_f1 released"; }
say "chain0e finished"
