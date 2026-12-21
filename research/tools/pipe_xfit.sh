# Cross-fit route, evaluation part (CPU). env: X = run (e.g. x01_f0), FLOOR = class-score floor for reading the dumps (default 0.05)
# waits for the b12 and fold dumps of $X; tables -> embedding classifier -> policy model (with / without attention between
# chains) -> second-stage comparison on b12 (which this pipeline never saw), five feature sets side by side:
#   base | +es (embedding classifier) | +es+fam (template familiarity) | +es+fam+pol (policy model) | +es+fam+pol0 (policy without context)
#   variants inside a run: val = b12 only (5-fold) | extra only = fold wells only | val+extra = both
cd /workspace/rogii/work
R=/workspace/rogii/work/runs; D=$R/$X; FL=${FLOOR:-0.05}; TAGX=${X}_f${FL}
export MIN_PROB=$FL
L=/workspace/rogii/work/logs; V=/workspace/scratch/xf; mkdir -p $V
until [ -e $D/pred_fvall/DONE ] && [ -e $D/pred_ffold/DONE ]; do sleep 20; done
say() { echo "$(date -u +%H:%M:%S) $*"; }
SFX=""; [ "$FL" != "0.05" ] && SFX="_f$FL"
for T in pred_fvall pred_ffold; do
  if [ ! -e $D/$T/cands$SFX.parquet ]; then
    for i in 0 1 2; do LOG=$L/xf_${TAGX}_${T}_t$i.log bash cpu.sh 8 tools/stage2.py tpart $D/$T $i 3 & done; wait
    : > $L/xf_${TAGX}_${T}_tm.log; LOG=$L/xf_${TAGX}_${T}_tm.log bash cpu.sh 4 tools/stage2.py tmerge $D/$T 3
    [ -n "$SFX" ] && cp $D/$T/cands.parquet $D/$T/cands$SFX.parquet
  fi
  say "table $T: $(grep -v -i warn $L/xf_${TAGX}_${T}_tm.log 2>/dev/null | grep wells | tail -1 | cut -c1-150)"
done
# views: one folder per (dump, floor) so that runs with different floors / feature sets do not overwrite each other
view() {  # <src dump dir> <name>
  rm -rf $V/$2; mkdir -p $V/$2; for f in $1/*.npz; do ln -s "$f" $V/$2/$(basename "$f"); done; ln -s $1/emb $V/$2/emb; cp $1/cands$SFX.parquet $V/$2/cands.parquet
}
view $D/pred_fvall ${TAGX}_val; view $D/pred_ffold ${TAGX}_fold
: > $L/xf_${TAGX}_es.log; : > $L/xf_${TAGX}_pol.log; : > $L/xf_${TAGX}_pol0.log
LOG=$L/xf_${TAGX}_es.log bash cpu.sh 8 tools/embscore.py $V/${TAGX}_fold $V/${TAGX}_val 4 &
LOG=$L/xf_${TAGX}_pol.log bash cpu.sh 8 tools/policy.py $V/${TAGX}_fold $V/${TAGX}_val 4 '{"ctx":1,"tag":"pol"}' &
LOG=$L/xf_${TAGX}_pol0.log bash cpu.sh 8 tools/policy.py $V/${TAGX}_fold $V/${TAGX}_val 4 '{"ctx":0,"tag":"pol0"}' &
wait
say "embedding classifier: $(grep -E 'OUT-OF-FOLD|applied' $L/xf_${TAGX}_es.log | cut -c1-200 | tr '\n' ' ')"
say "policy (context):    $(grep -E 'OUT-OF-FOLD|applied' $L/xf_${TAGX}_pol.log | cut -c1-200 | tr '\n' ' ')"
say "policy (no context): $(grep -E 'OUT-OF-FOLD|applied' $L/xf_${TAGX}_pol0.log | cut -c1-200 | tr '\n' ' ')"
P='{"n_estimators":900,"num_leaves":31,"min_child_samples":60}'
V3="[[\"val\",0.0,$P],[\"extra only\",-1.0,$P],[\"val+extra\",1.0,$P]]"
V2="[[\"extra only\",-1.0,$P],[\"val+extra\",1.0,$P]]"
FS="fold:$(echo $X | sed 's/.*_f//'):2"
run() {  # <name> <variants> <env...>
  n=$1; vv=$2; shift 2
  rm -rf $V/${TAGX}_val_$n; mkdir -p $V/${TAGX}_val_$n; for f in $V/${TAGX}_val/*; do ln -s "$f" $V/${TAGX}_val_$n/$(basename "$f"); done
  : > $L/xf_${TAGX}_cvx_$n.log
  env "$@" LOG=$L/xf_${TAGX}_cvx_$n.log bash cpu.sh 8 tools/stage2.py cvx $V/${TAGX}_val_$n $V/${TAGX}_fold 5 "$vv"
}
run base "$V3" USE_ES=0 &
run es "$V2" USE_ES=1 &
run esfam "$V2" USE_ES=1 USE_FAM=1 FAM_SET=$FS &
run esfampol "$V2" USE_ES=1 USE_FAM=1 USE_POL=1 POL_TAG=pol FAM_SET=$FS &
run esfampol0 "$V2" USE_ES=1 USE_FAM=1 USE_POL=1 POL_TAG=pol0 FAM_SET=$FS &
wait
for n in base es esfam esfampol esfampol0; do echo "== $n"; grep -v -i warn $L/xf_${TAGX}_cvx_$n.log | grep -E "^held-out|^\[|Trace|Error" | cut -c1-230; done
# the fold's own out-of-fold wells as an evaluation set (1,281 wells, 5-fold second stage inside them): the bench for
# first-stage experiments, and the cross-fitted scores that pseudo-labels for these wells are made from
benchcv() {  # <name> <env...>
  n=$1; shift
  rm -rf $V/${TAGX}_fold_$n; mkdir -p $V/${TAGX}_fold_$n; for f in $V/${TAGX}_fold/*; do ln -s "$f" $V/${TAGX}_fold_$n/$(basename "$f"); done
  : > $L/xf_${TAGX}_bench_$n.log
  env "$@" S2_PARAMS="$P" LOG=$L/xf_${TAGX}_bench_$n.log bash cpu.sh 8 tools/stage2.py cv $V/${TAGX}_fold_$n 5
}
benchcv base USE_ES=0 &
benchcv esfampol USE_ES=1 USE_FAM=1 USE_POL=1 POL_TAG=pol FAM_SET=$FS &
wait
for n in base esfampol; do echo "== bench (fold wells, 5-fold) $n"; grep -v -i warn $L/xf_${TAGX}_bench_$n.log | grep -E "^BEST|^\[prob tau=0.6|Trace|Error" | cut -c1-230; done
say "XFIT $TAGX FINISHED"
