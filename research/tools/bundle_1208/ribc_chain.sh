# After the COLOUR specialist's training: strands colour by colour (exact-colour regions) + unfiltered strands (the others)
# -> held-out strand read -> substituted dump -> single pipeline -> controlled comparison; then test regions.
# env: SPEC (run), TAG, BASE (default d10_cst), GPU (default 2), CKPT (default final.pt)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W
SPEC=${SPEC:?}; TAG=${TAG:?}; BASE=${BASE:-d10_cst}; GPU=${GPU:-2}; CK=$R/$SPEC/${CKPT:-final.pt}; O=$R/$SPEC/rib; PR=${BASE%_cst}${TAG}_cst; b=${BASE%_cst}
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $CK ]; do sleep 20; done; sleep 45
say "checkpoint $CK present; GPU $GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"
export CUDA_VISIBLE_DEVICES=""
J=$(/workspace/env/bin/python - <<PY
import sys, os
sys.path.insert(0, '$W/tools')
import mkrun
run = '$R/$SPEC'; name = 'xlib_ribc_${TAG}_$(date +%s)'
jobs = [dict(crops_table='$B/crops.parquet', out_dir='$O/gt_col', by_color=True), dict(crops_table='$B/crops.parquet', out_dir='$O/gt', by_color=False),
        dict(crops_table='$B/regions_val_${b}_ok.parquet', out_dir='$O/val_col', by_color=True), dict(crops_table='$B/regions_val_${b}_ok.parquet', out_dir='$O/val', by_color=False),
        dict(crops_table='$B/regions_test_${b}_ok.parquet', out_dir='$O/test_col', by_color=True), dict(crops_table='$B/regions_test_${b}_ok.parquet', out_dir='$O/test', by_color=False)]
cfg = dict(ckpt='$CK', bucket=True, zoom=3, keep_p=0.05, cores=6, need_gpu_gb=16, jobs=jobs)
mkrun.snapshot(run, name); print(mkrun.entry(run, name, 'ribbon', cfg, 'ribc_${TAG}.py'))
PY
)
say "entry $J"; bash /workspace/launch.sh $GPU "gpu-host-${GPU}" "$J" < /dev/null 2>&1 | tail -1 | cut -c1-100
wt() { until [ -e $O/$1/DONE ] || grep -q EXCEPTION $O/$1/ribbon.log 2>/dev/null; do sleep 10; done; say "$1: $(tail -1 $O/$1/ribbon.log | cut -c1-140)"; }
wt gt_col; wt gt
for pm in 0.0 0.3; do
  PMIN=$pm FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_eval_${TAG}_col_$pm.log bash cpu.sh 8 $B/rib_eval.py $O/gt_col $R/$BASE/pred_fvall ${TAG}col$pm > /dev/null 2>&1
  PMIN=$pm ONLY_DIR=$O/gt_col FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_eval_${TAG}_unf_$pm.log bash cpu.sh 8 $B/rib_eval.py $O/gt $R/$BASE/pred_fvall ${TAG}unf$pm > /dev/null 2>&1
  echo "== strand read, min prob $pm, exact-colour crops: colour by colour"; grep -v -i "warn\|old reading" $W/logs/ribc_eval_${TAG}_col_$pm.log | tail -5 | cut -c1-220
  echo "== same crops, the same model unfiltered"; grep -v -i "warn\|old reading\|production\|candidates from" $W/logs/ribc_eval_${TAG}_unf_$pm.log | tail -3 | cut -c1-220
done
wt val_col; wt val
FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_val.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_fvall $B/regions_val_${b}.parquet $O/val_col $R/$PR/pred_fvall $O/val > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_val.log | tail -1 | cut -c1-300)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
V=s20s_${PR%_cst} SUBP=$R/$PR/pred_fvall/_sub.parquet bash $B/rib_ctrl.sh > $W/logs/ribc_ctrl_${TAG}.log 2>&1; grep -v -i warn $W/logs/ribc_ctrl_${TAG}.log | grep -A 9 "fitted on the substituted" | cut -c1-240
wt test_col; wt test
FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_test.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_ftest $B/regions_test_${b}.parquet $O/test_col $R/$PR/pred_ftest $O/test > /dev/null 2>&1; say "test dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_test.log | tail -1 | cut -c1-300)"
say "RIBC CHAIN $TAG DONE"
