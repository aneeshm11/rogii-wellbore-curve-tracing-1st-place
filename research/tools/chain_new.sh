# Train a model on one GPU (fresh or resumed), then dump the listed well sets.
# env: GPU, E (run), CFG (training cfg json), STEPS (final step, must equal cfg steps), DUMPS (default "fvall:val_all ftest:test"),
#      WAITLOG / WAITFOR (optional: start only after this marker line appears in that log)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728)); DUMPS=${DUMPS:-fvall:val_all ftest:test}
if [ -n "${WAITLOG:-}" ]; then until grep -q "$WAITFOR" "$WAITLOG" 2>/dev/null; do sleep 15; done; sleep 20; fi
J=$($P tools/mkrun.py train $E "$CFG")
echo "$(date -u +%H:%M:%S) --- launch" >> $R/$E/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "$E launched on GPU $GPU ($STEPS steps)"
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
for spec in $DUMPS; do
  name=${spec%%:*}; wells=${spec#*:}
  J=$($P tools/mkrun.py predict $E $name "{\"ckpt\":\"$R/$E/final.pt\",\"wells\":\"$wells\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
  bash $L $GPU "$T" "$J" < /dev/null
  until [ -e $R/$E/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$E/pred_$name/predict.log 2>/dev/null; do sleep 10; done
  say "$E $name: $(ls $R/$E/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
done
say "CHAIN $E FINISHED"
