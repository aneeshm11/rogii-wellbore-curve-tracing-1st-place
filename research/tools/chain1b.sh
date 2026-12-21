# GPU 1 from 21:40 UTC 12-06: (1) c09_all (already training) -> final -> test dump;
# (2) i01_s77: independent ConvNeXt-S from ImageNet weights, seed 77, resumed at step 763 with a 30,000-step schedule,
#     b12 held out (it must be validated) -> held-out dump -> test dump.
cd /workspace/rogii/work
GPU=1; P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
waitrun() {   # run, final step
  while true; do
    last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$1/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
    case "$last" in
      *"=== done at step $2,"*) break;;
      *EXCEPTION*) say "$1 FAILED: $(grep -A8 EXCEPTION $R/$1/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; exit 1;;
      *"=== done at step"*) say "$1 was stopped early - queue ends"; exit 1;;
    esac
    sleep 15
  done
  say "$1 finished ($(grep -c OOM $R/$1/train.log) OOM skips)"; cp $R/$1/last.pt $R/$1/final.pt.tmp && mv $R/$1/final.pt.tmp $R/$1/final.pt; sleep 15
}
dump() {    # run, name, wells
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$R/$1/final.pt\",\"wells\":\"$3\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
  bash $L $GPU "$T" "$J" < /dev/null
  until [ -e $R/$1/pred_$2/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$1/pred_$2/predict.log 2>/dev/null; do sleep 10; done
  say "$1 $2: $(ls $R/$1/pred_$2/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
}
waitrun c09_all 3000
dump c09_all ftest test
E=i01_s77; STEPS=30000
J=$($P tools/mkrun.py train $E "{\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":2e-4,\"warmup\":500,\"workers\":6,\"val_every\":3000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":77,\"crop_h\":1024,\"px_budget\":$((10*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":0.0}")
echo "$(date -u +%H:%M:%S) --- launch" >> $R/$E/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "$E launched on GPU $GPU ($STEPS steps)"
waitrun $E $STEPS
dump $E fvall val_all
dump $E ftest test
say "CHAIN1B FINISHED"
