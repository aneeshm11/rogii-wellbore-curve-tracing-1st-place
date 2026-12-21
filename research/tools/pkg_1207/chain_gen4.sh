# Next generation on one GPU, starts when the previous queue has finished:
#   $NEW = $BASE + 24,000 supervised steps (the recipe of c03_long / c10_long) -> $ST = $NEW + 2,400 self-training steps on $PSEUDO
#   (falls back to $PSEUDO_FALLBACK if $PSEUDO is not there yet) -> held-out dumps of both -> test dumps of both.
# env: GPU, BASE, NEW, ST, SEED, STEPS, PSEUDO, PSEUDO_FALLBACK, WAITLOG, WAITFOR; dump mode from pkg/gen4_dumps.txt (both | st)
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
until grep -q "$WAITFOR" "$WAITLOG" 2>/dev/null; do sleep 20; done; sleep 30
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
dump2() {  # <name> <wells>
  for e in $NEW $ST; do
    J=$($P tools/mkrun.py predict $e $1 "{\"ckpt\":\"$R/$e/final.pt\",\"wells\":\"$2\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
    bash $L $GPU "$T" "$J" < /dev/null; sleep 20
  done
  for e in $NEW $ST; do
    until [ -e $R/$e/pred_$1/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$e/pred_$1/predict.log 2>/dev/null; do sleep 10; done
    say "$e $1: $(ls $R/$e/pred_$1/ | grep -v part | grep -c 'npz$') wells dumped"
  done; sleep 10
}
CFG=$(B=$BASE S=$SEED NSTEPS=$STEPS $P - <<'PY'
import json, os
c = json.load(open('/workspace/rogii/work/runs/c03_long/cfg.json'))
for k in ('exp', 'run_dir'): c.pop(k, None)
c.update(init='/workspace/rogii/work/runs/%s/final.pt' % os.environ['B'], steps=int(os.environ['NSTEPS']), seed=int(os.environ['S']))
print(json.dumps(c))
PY
)
J=$($P tools/mkrun.py train $NEW "$CFG"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/$NEW/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "$NEW launched on GPU $GPU (from $BASE, $STEPS steps)"
waitrun $NEW $STEPS
PS=$PSEUDO; [ -e $PS/wells.parquet ] || PS=$PSEUDO_FALLBACK; say "self-training set: $PS"
CFG=$(N=$NEW S=$SEED Q=$PS $P - <<'PY'
import json, os
c = json.load(open('/workspace/rogii/work/runs/c04_st/cfg.json'))
for k in ('exp', 'run_dir'): c.pop(k, None)
c.update(init='/workspace/rogii/work/runs/%s/final.pt' % os.environ['N'], pseudo=os.environ['Q'], seed=int(os.environ['S']) + 1)
print(json.dumps(c))
PY
)
J=$($P tools/mkrun.py train $ST "$CFG"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/$ST/train.log
bash $L $GPU "$T" "$J" < /dev/null; say "$ST launched on GPU $GPU"
waitrun $ST 2400
MODE=$(cat /workspace/scratch/pkg/gen4_dumps.txt 2>/dev/null || echo both); say "dump mode: $MODE"
if [ "$MODE" = "st" ]; then
  for spec in fvall:val_all ftest:test; do
    name=${spec%%:*}; wells=${spec#*:}
    J=$($P tools/mkrun.py predict $ST $name "{\"ckpt\":\"$R/$ST/final.pt\",\"wells\":\"$wells\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
    bash $L $GPU "$T" "$J" < /dev/null; sleep 20
  done
  for name in fvall ftest; do
    until [ -e $R/$ST/pred_$name/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$ST/pred_$name/predict.log 2>/dev/null; do sleep 10; done
    say "$ST $name: $(ls $R/$ST/pred_$name/ | grep -v part | grep -c 'npz$') wells dumped"
  done
else
  dump2 fvall val_all; dump2 ftest test
fi
say "CHAIN GEN4 FINISHED"
