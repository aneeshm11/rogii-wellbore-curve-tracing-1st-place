# After the specialist's training: (a) held-out read on the annotated bundle crops, (b) specialist on the predicted
# regions of the held-out wells -> substituted dump -> single pipeline (held-out CV), (c) the same regions on test.
# env: SPEC (specialist run), TAG (short name), BASE (base run, default d10_cst), GPU (default 2), CKPT (default final.pt)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W
SPEC=${SPEC:?}; TAG=${TAG:?}; BASE=${BASE:-d10_cst}; GPU=${GPU:-2}; CK=$R/$SPEC/${CKPT:-final.pt}; O=$R/$SPEC/rib; PR=${BASE%_cst}${TAG}_cst
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $CK ]; do sleep 20; done; sleep 45
say "checkpoint $CK present; GPU $GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"
export CUDA_VISIBLE_DEVICES=""
J=$(/workspace/env/bin/python - <<PY
import sys, os
sys.path.insert(0, '$W/tools')
import mkrun
run = '$R/$SPEC'; name = 'xlib_rib_${TAG}_$(date +%s)'
jobs = [dict(crops_table='$B/crops.parquet', out_dir='$O/gt'), dict(crops_table='$B/regions_val_${BASE%_cst}_ok.parquet', out_dir='$O/val'), dict(crops_table='$B/regions_test_${BASE%_cst}_ok.parquet', out_dir='$O/test')]
cfg = dict(ckpt='$CK', bucket=True, zoom=3, keep_p=0.05, cores=6, need_gpu_gb=16, jobs=jobs)
mkrun.snapshot(run, name); print(mkrun.entry(run, name, 'ribbon', cfg, 'rib_${TAG}.py'))
PY
)
say "entry $J"; bash /workspace/launch.sh $GPU "gpu-host-${GPU}" "$J" < /dev/null 2>&1 | tail -1 | cut -c1-100
until [ -e $O/gt/DONE ] || grep -q EXCEPTION $O/gt/ribbon.log 2>/dev/null; do sleep 10; done
say "gt crops: $(tail -1 $O/gt/ribbon.log | cut -c1-120)"
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rib_eval_$TAG.log bash cpu.sh 8 $B/rib_eval.py $O/gt $R/$BASE/pred_fvall $TAG > /dev/null 2>&1; grep -v -i warn $W/logs/rib_eval_$TAG.log | tail -7 | cut -c1-200
until [ -e $O/val/DONE ] || grep -q EXCEPTION $O/val/ribbon.log 2>/dev/null; do sleep 10; done
say "val regions: $(tail -1 $O/val/ribbon.log | cut -c1-120)"
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rib_dump_${TAG}_val.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_fvall $B/regions_val_${BASE%_cst}.parquet $O/val $R/$PR/pred_fvall > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/rib_dump_${TAG}_val.log | tail -1 | cut -c1-260)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
until [ -e $O/test/DONE ] || grep -q EXCEPTION $O/test/ribbon.log 2>/dev/null; do sleep 10; done
say "test regions: $(tail -1 $O/test/ribbon.log | cut -c1-120)"
FAM_SET=all MIN_PROB=0 LOG=$W/logs/rib_dump_${TAG}_test.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_ftest $B/regions_test_${BASE%_cst}.parquet $O/test $R/$PR/pred_ftest > /dev/null 2>&1; say "test dump: $(grep -v -i warn $W/logs/rib_dump_${TAG}_test.log | tail -1 | cut -c1-260)"
say "RIB CHAIN $TAG DONE"
