# One fine-tune experiment on the full-data model, evaluated on b12.  env: GPU (0|1), ARM (run name), CFGX (extra training cfg json
# fragment starting with a comma), STEPS (default 4000), LR (default 1e-4), BASE (default c03_long), PXB (crops per batch, default 9)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
STEPS=${STEPS:-4000}; LR=${LR:-1e-4}; BASE=${BASE:-c03_long}; PXB=${PXB:-9}
J=$($P tools/mkrun.py train $ARM "{\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":$LR,\"warmup\":150,\"workers\":6,\"val_every\":1000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":51,\"crop_h\":1024,\"px_budget\":$((PXB*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"init\":\"$R/$BASE/final.pt\"${CFGX:-}}")
echo "$(date -u +%H:%M:%S) --- launch" >> $R/$ARM/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "$ARM training launched on GPU $GPU (from $BASE, $STEPS steps)"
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
J=$($P tools/mkrun.py predict $ARM fvall "{\"ckpt\":\"$R/$ARM/final.pt\",\"wells\":\"val_all\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true}")
bash $L $GPU "$T" "$J" < /dev/null
until [ -e $R/$ARM/pred_fvall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$ARM/pred_fvall/predict.log 2>/dev/null; do sleep 10; done
say "$ARM fvall: $(ls $R/$ARM/pred_fvall/ | grep -v part | grep -c 'npz$') wells dumped"
say "FT_ARM $ARM FINISHED"
