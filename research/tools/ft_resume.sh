# resume a paused fine-tune arm (its run.py resumes from last.pt), then dump b12.  env: GPU, ARM, STEPS (default 4000)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
STEPS=${STEPS:-4000}
rm -f $R/$ARM/STOP; echo "$(date -u +%H:%M:%S) --- launch" >> $R/$ARM/train.log
bash $L $GPU "$T" $R/$ARM/run.py < /dev/null; say "$ARM resumed on GPU $GPU"
while true; do
  last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$ARM/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
  case "$last" in
    *"=== done at step $STEPS,"*) break;;
    *EXCEPTION*) say "$ARM FAILED: $(grep -A8 EXCEPTION $R/$ARM/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; exit 1;;
    *"=== done at step"*) say "$ARM was stopped early"; exit 1;;
  esac
  sleep 15
done
say "$ARM finished"; cp $R/$ARM/last.pt $R/$ARM/final.pt.tmp && mv $R/$ARM/final.pt.tmp $R/$ARM/final.pt; sleep 15
J=$($P tools/mkrun.py predict $ARM fvall "{\"ckpt\":\"$R/$ARM/final.pt\",\"wells\":\"val_all\",\"px_budget\":$((4*1664*1728)),\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05,\"dump_emb\":true}")
bash $L $GPU "$T" "$J" < /dev/null
until [ -e $R/$ARM/pred_fvall/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$ARM/pred_fvall/predict.log 2>/dev/null; do sleep 10; done
say "$ARM fvall: $(ls $R/$ARM/pred_fvall/ | grep -v part | grep -c 'npz$') wells dumped"
say "FT_ARM $ARM FINISHED"
