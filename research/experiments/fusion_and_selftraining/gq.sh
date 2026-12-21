# GPU job queue driven by a plan file that can be appended to while it runs.   env: GPU, PLAN
# plan lines (no spaces inside a field):
#   wait <file> <pattern>                      block until the pattern appears in the file
#   dump <exp> <fvall|ftest|fvall,ftest>       dumps of runs/<exp>/final.pt (listed tags side by side)
#   train <exp> <base cfg run> <steps> <json>  fine-tune (cfg of the base run + overrides), final.pt written at the end
#   resume <exp> <steps>                       continue runs/<exp> from its last.pt (STOP file removed), final.pt at the end
#   waitrun <exp> <steps>                      wait for a run launched elsewhere to finish, then write its final.pt
#   end                                        stop
# 12-12: every train / resume first RESTARTS the GPU host process of the card: a host that ran dumps keeps their CUDA cache,
# and three arms died of it on 12-11 (OOM at step 2,473; preflight at 77.7 GB used; OOM at start).
cd /workspace/rogii/work
P=/workspace/env/bin/python; L=/workspace/launch.sh; T="${QLABEL:-gpu-host-${GPU}"; R=/workspace/rogii/work/runs
export CUDA_VISIBLE_DEVICES=""
say() { echo "$(date -u +%H:%M:%S) $*"; }
BIG=$((4*1664*1728))
fresh_host() {   # stop + start the GPU host process of this card (only the queue uses it between lines)
  bash $L $GPU "$T" stop < /dev/null > /dev/null 2>&1; sleep 5
  bash $L $GPU "$T" < /dev/null > /dev/null 2>&1; sleep 3
  say "host restarted on GPU $GPU ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU))"
}
waitrun() {  # <exp> <steps>
  while true; do
    last=$(awk '/--- launch/{buf=""} {buf=buf "\n" $0} END{print buf}' $R/$1/train.log 2>/dev/null | grep -E "=== done at step|EXCEPTION" | tail -1)
    case "$last" in
      *"=== done at step $2,"*) break;;
      *EXCEPTION*) say "$1 FAILED: $(grep -A8 EXCEPTION $R/$1/train.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; return 1;;
      *"=== done at step"*) say "$1 was stopped early"; return 1;;
    esac
    sleep 15
  done
  say "$1 finished ($(grep -c OOM $R/$1/train.log) OOM skips)"; cp $R/$1/last.pt $R/$1/final.pt.tmp && mv $R/$1/final.pt.tmp $R/$1/final.pt; sleep 15
}
i=0
while true; do
  n=$(grep -c . $PLAN)
  if [ $i -ge $n ]; then sleep 15; continue; fi
  i=$((i+1)); line=$(sed -n "${i}p" $PLAN); set -- $line
  case "$1" in
    end) say "QUEUE END"; exit 0;;
    wait) say "waiting for '$3' in $(basename $2)"; until grep -q "$3" $2 2>/dev/null; do sleep 10; done;;
    dump)
      e=$2; tags=$(echo $3 | tr ',' ' ')
      if [ ! -e $R/$e/final.pt ]; then say "dump $e: no final.pt - skipped"; continue; fi
      for t in $tags; do
        if [ -e $R/$e/pred_$t/DONE ]; then say "$e $t: already dumped"; continue; fi
        wl=test; [ "$t" = "fvall" ] && wl=val_all; [ "$t" = "fhf" ] && wl="ids:/workspace/scratch/plan/hf925_ids.parquet"
        J=$($P tools/mkrun.py predict $e $t "{\"ckpt\":\"$R/$e/final.pt\",\"wells\":\"$wl\",\"px_budget\":$BIG,\"cores\":8,\"threads\":3,\"need_gpu_gb\":30,\"keep_p\":0.05}")
        bash $L $GPU "$T" "$J" < /dev/null > /dev/null 2>&1; say "$e $t dump launched on GPU $GPU"; sleep 25
      done
      for t in $tags; do
        until [ -e $R/$e/pred_$t/DONE ] || grep -q -E "EXCEPTION|STOP:" $R/$e/pred_$t/predict.log 2>/dev/null; do sleep 10; done
        say "$e $t: $(ls $R/$e/pred_$t/ | grep -v part | grep -c 'npz$') wells dumped $(grep -c EXCEPTION $R/$e/pred_$t/predict.log 2>/dev/null | sed 's/^0$//; s/^[1-9].*/(EXCEPTION in the log)/')"
      done; sleep 10;;
    train)
      e=$2; base=$3; steps=$4; ovr=$5
      if [ -e $R/$e ]; then say "train $e: run exists - skipped"; continue; fi
      CFG=$(BASECFG=$base OVR="$ovr" NST=$steps $P - <<'PY'
import json, os
c = json.load(open('/workspace/rogii/work/runs/%s/cfg.json' % os.environ['BASECFG']))
for k in ('exp', 'run_dir'): c.pop(k, None)
c.update(json.loads(os.environ['OVR'])); c['steps'] = int(os.environ['NST']); print(json.dumps(c))
PY
)
      fresh_host
      J=$($P tools/mkrun.py train $e "$CFG"); echo "$(date -u +%H:%M:%S) --- launch" >> $R/$e/train.log
      bash $L $GPU "$T" "$J" < /dev/null > /dev/null 2>&1; say "$e launched on GPU $GPU ($steps steps from $(echo "$ovr" | grep -o 'runs/[a-z0-9_]*' | head -1))"
      waitrun $e $steps || say "$e did not finish - queue continues";;
    resume)
      e=$2; steps=$3
      if [ ! -e $R/$e/run.py ] || [ ! -e $R/$e/last.pt ]; then say "resume $e: no run.py / last.pt - skipped"; continue; fi
      fresh_host
      rm -f $R/$e/STOP; echo "$(date -u +%H:%M:%S) --- launch" >> $R/$e/train.log
      bash $L $GPU "$T" "$R/$e/run.py" < /dev/null > /dev/null 2>&1; say "$e resumed on GPU $GPU (to $steps steps)"
      waitrun $e $steps || say "$e did not finish - queue continues";;
    waitrun)
      say "waiting for $2 to reach step $3"; waitrun $2 $3 || say "$2 did not finish";;
    *) say "unknown plan line: $line";;
  esac
done
