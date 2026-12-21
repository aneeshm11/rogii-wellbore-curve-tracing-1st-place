# GPU 0 (18:25 UTC 12-06): after the independence probe's dump, resume the ConvNeXt-B run e01_cnb (step 16,151 of 36,000)
# so that the GPU does not idle while the probe is being scored; if the probe says an independent member adds nothing,
# the run is stopped by its STOP file and the queue ends. Otherwise: finish -> held-out dump -> test dump.
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-0"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728)); E=e01_cnb; STEPS=36000
until [ -e $R/e01_cnb/pred_e16vall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/e01_cnb/pred_e16vall/predict.log 2>/dev/null; do sleep 10; done; sleep 15
rm -f $R/$E/STOP; echo "$(date -u +%H:%M:%S) --- launch" >> $R/$E/train.log
bash $L 0 "$T" $R/$E/run.py < /dev/null; say "$E resumed"
while true; do
  last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$E/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
  case "$last" in
    *"=== done at step $STEPS,"*) break;;
    *EXCEPTION*) say "$E FAILED: $(grep -A8 EXCEPTION $R/$E/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; exit 1;;
    *"=== done at step"*) say "$E was stopped before step $STEPS - queue ends"; exit 1;;
  esac
  sleep 15
done
say "$E finished"; cp $R/$E/last.pt $R/$E/final.pt.tmp && mv $R/$E/final.pt.tmp $R/$E/final.pt; sleep 15
for spec in "fvall val_all" "ftest test"; do
  set -- $spec
  J=$($P tools/mkrun.py predict $E $1 "{\"ckpt\":\"$R/$E/final.pt\",\"wells\":\"$2\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true,\"dump_thr\":[0.3,0.4,0.6,0.7]}")
  bash $L 0 "$T" "$J" < /dev/null
  until [ -e $R/$E/pred_$1/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$E/pred_$1/predict.log 2>/dev/null; do sleep 10; done
  say "$E $1: $(ls $R/$E/pred_$1/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
done
say "chain0g finished"
