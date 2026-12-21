# GPU 0 queue (2026-12-06, second version): cross-fitted first stage.
#   x01_f0 (resumes; trains without fold 0) -> dumps: b12, fold-0 sample, test
#   x02_f1 (trains without fold 1)          -> dumps: b12, fold-1 sample, test
# A run only counts as finished when its log says "done at step <its last step>" (a STOP file also prints "done").
# A file runs/HOLD_<step name> makes the queue wait before that step.
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728)); STEPS=18000
hold() { while [ -e $R/HOLD_$1 ]; do sleep 20; done; }
wait_train() {  # <exp> <steps>   only log lines after the last "--- launch" marker count
  while true; do
    last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$1/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
    case "$last" in
      *"=== done at step $2,"*) break;;
      *EXCEPTION*) say "$1 FAILED: $(grep -A6 EXCEPTION $R/$1/train.log | tail -1 | cut -c1-160)"; exit 1;;
      *"=== done at step"*) say "$1 was STOPPED before step $2 - queue ends here"; exit 1;;
    esac
    sleep 15
  done
  say "$1 finished: $(grep '=== done' $R/$1/train.log | tail -1 | cut -c1-90)"; cp $R/$1/last.pt $R/$1/final.pt.tmp && mv $R/$1/final.pt.tmp $R/$1/final.pt; sleep 15
}
predict() {  # <exp> <tag> <wells spec> [extra cfg json fragment, starting with a comma]
  hold "$1_$2"
  if [ -e $R/$1/pred_$2/DONE ]; then say "$1 $2 already dumped"; return; fi
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$R/$1/final.pt\",\"wells\":\"$3\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.01,\"dump_emb\":true${4:-}}")
  bash $L 0 "$T" "$J" < /dev/null
  until [ -e $R/$1/pred_$2/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$1/pred_$2/predict.log 2>/dev/null; do sleep 10; done
  if [ ! -e $R/$1/pred_$2/DONE ]; then say "$1 $2 dump FAILED/STOPPED"; exit 1; fi
  say "$1 $2: $(ls $R/$1/pred_$2/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
}
train_fold() {  # <exp> <fold> <seed>     (a run directory with last.pt resumes by itself)
  hold "$1"
  if [ -e $R/$1/run.py ] && [ -e $R/$1/last.pt ]; then J=$R/$1/run.py; say "$1 resumes from last.pt"
  else J=$($P tools/mkrun.py train $1 "{\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":2e-4,\"warmup\":500,\"workers\":6,\"val_every\":3000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":$3,\"crop_h\":1024,\"px_budget\":$((10*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"fold\":[$2,2],\"init\":\"$R/a01r_s1024/ema_012000.pt\"${XCFG:-}}"); fi
  rm -f $R/$1/STOP; mkdir -p $R/$1; echo "$(date -u +%H:%M:%S) --- launch" >> $R/$1/train.log
  bash $L 0 "$T" "$J" < /dev/null; say "$1 training launched"; sleep 30
}
wait_train x01_f0 $STEPS
predict x01_f0 fvall val_all ',"dump_thr":[0.3,0.4,0.6,0.7]'
predict x01_f0 ffold foldS:0:2
predict x01_f0 ftest test ',"dump_thr":[0.3,0.4,0.6,0.7]'
train_fold x02_f1 1 11
wait_train x02_f1 $STEPS
predict x02_f1 fvall val_all ',"dump_thr":[0.3,0.4,0.6,0.7]'
predict x02_f1 ffold foldS:1:2
predict x02_f1 ftest test ',"dump_thr":[0.3,0.4,0.6,0.7]'
say "chain finished"
