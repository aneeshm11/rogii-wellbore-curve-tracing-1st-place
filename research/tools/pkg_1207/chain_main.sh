# GPU 1, main lineage: (c10_long is training) -> c12_long = c10_long + 24,000 supervised steps, started the moment c10 ends
# -> c13_st = c12_long + 2,400 self-training steps (pseudo-labels of the c10/c11 pipeline if ready) -> dumps (mode file: st | both)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; GPU=1; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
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
waitrun c10_long 24000
train c12_long c03_long "{\"init\":\"$R/c10_long/final.pt\",\"steps\":24000,\"seed\":12}"
waitrun c12_long 24000
PS=/workspace/rogii/work/pseudo/s12_h06_l02; [ -e $PS/wells.parquet ] || PS=/workspace/rogii/work/pseudo/s11_h06_l02; say "self-training set: $PS"
train c13_st c04_st "{\"init\":\"$R/c12_long/final.pt\",\"pseudo\":\"$PS\",\"seed\":13}"
waitrun c13_st 2400
MODE=$(cat /workspace/scratch/pkg/main_dumps.txt 2>/dev/null || echo st); say "dump mode: $MODE"
if [ "$MODE" = "both" ]; then dumpset fvall:val_all c12_long c13_st; dumpset ftest:test c12_long c13_st
else
  J=$($P tools/mkrun.py predict c13_st fvall "{\"ckpt\":\"$R/c13_st/final.pt\",\"wells\":\"val_all\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null; sleep 20
  J=$($P tools/mkrun.py predict c13_st ftest "{\"ckpt\":\"$R/c13_st/final.pt\",\"wells\":\"test\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}"); bash $L $GPU "$T" "$J" < /dev/null
  for name in fvall ftest; do
    until [ -e $R/c13_st/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/c13_st/pred_$name/predict.log 2>/dev/null; do sleep 10; done
    say "c13_st $name: $(ls $R/c13_st/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"
  done
fi
say "CHAIN MAIN FINISHED"
