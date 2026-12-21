# GPU 2, side branch + service for the main lineage:
#   (d10_cst = c04_st + 15,000 steps on labelled + pseudo-labelled wells is training) -> c11_st = c10_long + 2,400 self-training steps
#   -> dumps of c10_long and c11_st (held-out, then test) -> dumps of d10_cst -> d12_cst = d10_cst + $NS more steps -> its dumps
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; GPU=2; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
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
train() {  # <exp> <base cfg run> <json overrides>
  CFG=$(BASECFG=$2 OVR="$3" $P - <<'PY'
import json, os
c = json.load(open('/workspace/rogii/work/runs/%s/cfg.json' % os.environ['BASECFG']))
for k in ('exp', 'run_dir'): c.pop(k, None)
c.update(json.loads(os.environ['OVR'])); print(json.dumps(c))
PY
)
  J=$($P tools/mkrun.py train $1 "$CFG"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/$1/train.log
  bash $L $GPU "$T" "$J" < /dev/null; say "$1 launched on GPU $GPU"
}
dumpset() {  # <name:wells> <exp> [<exp> ...]: the listed models side by side
  name=${1%%:*}; wells=${1#*:}; shift
  for e in "$@"; do
    J=$($P tools/mkrun.py predict $e $name "{\"ckpt\":\"$R/$e/final.pt\",\"wells\":\"$wells\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
    bash $L $GPU "$T" "$J" < /dev/null; sleep 20
  done
  for e in "$@"; do
    until [ -e $R/$e/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$e/pred_$name/predict.log 2>/dev/null; do sleep 10; done
    say "$e $name: $(ls $R/$e/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"
  done; sleep 10
}
waitrun d10_cst 15000
until grep -q "c10_long finished" /workspace/rogii/work/logs/chain_main.log 2>/dev/null && [ -e $R/c10_long/final.pt ]; do sleep 15; done; sleep 20
train c11_st c04_st "{\"init\":\"$R/c10_long/final.pt\",\"pseudo\":\"/workspace/rogii/work/pseudo/s11_h06_l02\",\"seed\":11}"
waitrun c11_st 2400
dumpset fvall:val_all c10_long c11_st; dumpset ftest:test c10_long c11_st
J=$($P tools/mkrun.py predict d10_cst fvall "{\"ckpt\":\"$R/d10_cst/final.pt\",\"wells\":\"val_all\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null; sleep 20
J=$($P tools/mkrun.py predict d10_cst ftest "{\"ckpt\":\"$R/d10_cst/final.pt\",\"wells\":\"test\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null
for name in fvall ftest; do
  until [ -e $R/d10_cst/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/d10_cst/pred_$name/predict.log 2>/dev/null; do sleep 10; done
  say "d10_cst $name: $(ls $R/d10_cst/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"
done
NS=$(cat /workspace/scratch/pkg/side_steps.txt 2>/dev/null || echo 13000)
if [ "$NS" -gt 0 ]; then
  PS=/workspace/rogii/work/pseudo/s12_h06_l02; [ -e $PS/wells.parquet ] || PS=/workspace/rogii/work/pseudo/s11_h06_l02; say "branch cycle: $NS steps, pseudo set $PS"
  train d12_cst d10_cst "{\"init\":\"$R/d10_cst/final.pt\",\"pseudo\":\"$PS\",\"steps\":$NS,\"seed\":22}"
  waitrun d12_cst $NS
  J=$($P tools/mkrun.py predict d12_cst fvall "{\"ckpt\":\"$R/d12_cst/final.pt\",\"wells\":\"val_all\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null; sleep 20
  J=$($P tools/mkrun.py predict d12_cst ftest "{\"ckpt\":\"$R/d12_cst/final.pt\",\"wells\":\"test\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null
  for name in fvall ftest; do
    until [ -e $R/d12_cst/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/d12_cst/pred_$name/predict.log 2>/dev/null; do sleep 10; done
    say "d12_cst $name: $(ls $R/d12_cst/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"
  done
fi
say "CHAIN SIDE FINISHED"
