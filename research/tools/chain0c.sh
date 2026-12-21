# GPU 0, inserted between the first fold model's dumps and the second fold model (which waits on runs/HOLD_x02_f1):
#   c06_mp = c03_long + 3,000 steps with mask-piloted queries (first GPU run of that code) -> held-out dump.
# Question: do piloted queries reduce identity swapping inside bundles (1.1 pt of geometry loss, 0.62 in 9+ windows)?
# At the end the hold on the second fold model is released unless runs/KEEP_HOLD exists.
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/x01_f0/pred_ftest/DONE ]; do sleep 10; done; sleep 10
E=c06_mp; STEPS=3000
J=$($P tools/mkrun.py train $E "{\"backbone\":\"convnext_small\",\"steps\":$STEPS,\"lr\":1e-4,\"warmup\":150,\"workers\":6,\"val_every\":1000,\"val_batches\":30,\"max_bs\":24,\"min_agree\":0.5,\"ckpt_every\":500,\"log_every\":50,\"seed\":31,\"crop_h\":1024,\"px_budget\":$((7*1024*1728)),\"dup_iou\":0,\"w_mult\":0.0,\"scale\":[0.85,1.2],\"p_scale\":0.4,\"w_zone\":1.0,\"w_end\":1.0,\"mp_k\":12,\"w_mp\":1.0,\"init\":\"$R/c03_long/final.pt\"}")
echo "$(date -u +%H:%M:%S) --- launch" >> $R/$E/train.log
bash $L 0 "$T" "$J" < /dev/null; say "$E training launched"
while true; do
  last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$E/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
  case "$last" in
    *"=== done at step $STEPS,"*) break;;
    *EXCEPTION*) say "$E FAILED: $(grep -A8 EXCEPTION $R/$E/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; break;;
    *"=== done at step"*) say "$E was stopped early"; break;;
  esac
  sleep 15
done
if grep -q "=== done at step $STEPS," $R/$E/train.log; then
  say "$E finished: $(grep -c OOM $R/$E/train.log) OOM skips"; cp $R/$E/last.pt $R/$E/final.pt.tmp && mv $R/$E/final.pt.tmp $R/$E/final.pt; sleep 15
  J=$($P tools/mkrun.py predict $E fvall "{\"ckpt\":\"$R/$E/final.pt\",\"wells\":\"val_all\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true}")
  bash $L 0 "$T" "$J" < /dev/null
  until [ -e $R/$E/pred_fvall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$E/pred_fvall/predict.log 2>/dev/null; do sleep 10; done
  say "$E fvall: $(ls $R/$E/pred_fvall/ | grep -v part | grep -c 'npz$') wells dumped"
fi
[ -e $R/KEEP_HOLD ] || { rm -f $R/HOLD_x02_f1; say "hold on x02_f1 released"; }
say "chain0c finished"
