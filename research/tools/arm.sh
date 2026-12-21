# GPU 0: one first-stage experiment ("arm") on the bench.  env: ARM (run name), BASE (run to start from, default x01_f0),
# FOLD (fold held out, default 0), STEPS (default 3000), LR (default 1e-4), CFGX (extra json for the training cfg, starting
# with a comma), WAIT (optional file that must exist first), PXB (crops per batch, default 10)
# -> fine-tune -> dumps of the bench subset of the fold's out-of-fold wells and of b12 (scores down to 0.01, embeddings).
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BASE=${BASE:-x01_f0}; FOLD=${FOLD:-0}; STEPS=${STEPS:-3000}; LR=${LR:-1e-4}; PXB=${PXB:-10}
[ -n "${WAIT:-}" ] && until [ -e "$WAIT" ]; do sleep 10; done
J=$($P tools/mkrun.py train $ARM "{\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":$LR,\"warmup\":150,\"workers\":6,\"val_every\":1000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":41,\"crop_h\":1024,\"px_budget\":$((PXB*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"fold\":[$FOLD,2],\"init\":\"$R/$BASE/final.pt\"${CFGX:-}}")
echo "$(date -u +%H:%M:%S) --- launch" >> $R/$ARM/train.log
bash $L 0 "$T" "$J" < /dev/null; say "$ARM training launched (from $BASE, $STEPS steps)"
while true; do
  last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$ARM/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
  case "$last" in
    *"=== done at step $STEPS,"*) break;;
    *EXCEPTION*) say "$ARM FAILED: $(grep -A8 EXCEPTION $R/$ARM/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; exit 1;;
    *"=== done at step"*) say "$ARM was stopped early"; exit 1;;
  esac
  sleep 15
done
say "$ARM finished ($(grep -c OOM $R/$ARM/train.log) OOM skips)"; cp $R/$ARM/last.pt $R/$ARM/final.pt.tmp && mv $R/$ARM/final.pt.tmp $R/$ARM/final.pt; sleep 15
for spec in "fbench bench:$FOLD:2" "fvall val_all"; do
  set -- $spec
  J=$($P tools/mkrun.py predict $ARM $1 "{\"ckpt\":\"$R/$ARM/final.pt\",\"wells\":\"$2\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.01,\"dump_emb\":true}")
  bash $L 0 "$T" "$J" < /dev/null
  until [ -e $R/$ARM/pred_$1/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$ARM/pred_$1/predict.log 2>/dev/null; do sleep 10; done
  say "$ARM $1: $(ls $R/$ARM/pred_$1/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
done
say "ARM $ARM FINISHED"
