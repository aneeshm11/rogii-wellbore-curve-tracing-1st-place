# CPU: score an arm on the bench.  env: ARM, FOLD (default 0), REF (reference run, default x01_f0; its bench wells come from pred_ffold)
# tables -> one view over b12 + bench wells -> 5-fold second stage (base features) -> per-well scores; then the paired
# comparison with the reference scored the same way on the same wells (tools/arm_cmp.py).
cd /workspace/rogii/work
R=/workspace/rogii/work/runs; L=/workspace/rogii/work/logs; V=/workspace/scratch/bench; mkdir -p $V
FOLD=${FOLD:-0}; REF=${REF:-x01_f0}; export MIN_PROB=0.05
P='{"n_estimators":900,"num_leaves":31,"min_child_samples":60}'
until [ -e $R/$ARM/pred_fbench/DONE ] && [ -e $R/$ARM/pred_fvall/DONE ]; do sleep 20; done
for T in pred_fbench pred_fvall; do
  if [ ! -e $R/$ARM/$T/cands.parquet ]; then
    for i in 0 1 2; do LOG=$L/arm_${ARM}_${T}_t$i.log bash cpu.sh 8 tools/stage2.py tpart $R/$ARM/$T $i 3 & done; wait
    LOG=$L/arm_${ARM}_${T}_tm.log bash cpu.sh 4 tools/stage2.py tmerge $R/$ARM/$T 3
  fi
done
PY=/workspace/env/bin/python
CUDA_VISIBLE_DEVICES="" $PY tools/mkview.py $V/$ARM "bench:$FOLD:2+val_all" $R/$ARM/pred_fbench $R/$ARM/pred_fvall 2>&1 | grep -v -i warn | tail -1
if [ ! -e $V/$REF/s2_perwell.parquet ]; then
  CUDA_VISIBLE_DEVICES="" $PY tools/mkview.py $V/$REF "bench:$FOLD:2+val_all" $R/$REF/pred_ffold $R/$REF/pred_fvall 2>&1 | grep -v -i warn | tail -1
  : > $L/arm_${REF}_cv.log; S2_PARAMS="$P" LOG=$L/arm_${REF}_cv.log bash cpu.sh 8 tools/stage2.py cv $V/$REF 5 &
fi
: > $L/arm_${ARM}_cv.log; S2_PARAMS="$P" LOG=$L/arm_${ARM}_cv.log bash cpu.sh 8 tools/stage2.py cv $V/$ARM 5
wait
FAM_SET=fold:$FOLD:2 CUDA_VISIBLE_DEVICES="" $PY tools/arm_cmp.py $V/$REF $V/$ARM 2>&1 | grep -v -i warn
echo "ARM_EVAL $ARM FINISHED $(date -u +%H:%M:%S)"
