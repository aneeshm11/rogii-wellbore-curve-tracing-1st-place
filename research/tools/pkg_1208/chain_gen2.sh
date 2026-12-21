# GPU queue of the new generation on one GPU: (c10_long is training) -> c11_st = c10_long + 2,400 self-training steps
# -> held-out dumps of both -> test dumps of both.   env: GPU
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
waitrun() {  # <exp> <steps>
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
dump() {  # <exp> <name> <wells>
  J=$($P tools/mkrun.py predict $1 $2 "{\"ckpt\":\"$R/$1/final.pt\",\"wells\":\"$3\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
  bash $L $GPU "$T" "$J" < /dev/null
  until [ -e $R/$1/pred_$2/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$1/pred_$2/predict.log 2>/dev/null; do sleep 10; done
  say "$1 $2: $(ls $R/$1/pred_$2/ | grep -v part | grep -c 'npz$') wells dumped"; sleep 10
}
waitrun c10_long 24000
CFG=$($P - <<'PY'
import json
c = json.load(open('/workspace/rogii/work/runs/c04_st/cfg.json'))
for k in ('exp', 'run_dir'): c.pop(k, None)
c.update(init='/workspace/rogii/work/runs/c10_long/final.pt', pseudo='/workspace/rogii/work/pseudo/s11_h06_l02', seed=11)
print(json.dumps(c))
PY
)
J=$($P tools/mkrun.py train c11_st "$CFG"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/c11_st/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "c11_st launched on GPU $GPU"
waitrun c11_st 2400
dump c10_long fvall val_all; dump c11_st fvall val_all; dump c10_long ftest test; dump c11_st ftest test
say "CHAIN GEN2 FINISHED"
