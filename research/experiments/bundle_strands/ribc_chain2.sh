# After the COLOUR specialist's training (v2): held-out part first, test later on request.
#   A. GPU: annotated crops and predicted val regions, colour by colour and unfiltered
#   B. strand read; combination test (colour + unpaired unfiltered)
#   C. substituted dump (rgb / rgba / pal wells; exact-colour regions = colour strands + unpaired unfiltered strands; the others unfiltered) -> pipeline -> controlled comparison
# env: SPEC, TAG, BASE (d10_cst), GPU (2), CKPT (final.pt), HL (highlight strength at inference, 0 = erase the other colours),
#      NEXT (optional plan line appended to the GPU's plan when the GPU part is done)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; K=/workspace/scratch/pkg; cd $W
SPEC=${SPEC:?}; TAG=${TAG:?}; BASE=${BASE:-d10_cst}; GPU=${GPU:-2}; CK=$R/$SPEC/${CKPT:-final.pt}; O=$R/$SPEC/rib; PR=${BASE%_cst}${TAG}_cst; b=${BASE%_cst}; HL=${HL:-0}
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
        dict(crops_table='$B/regions_val_${b}_ok.parquet', out_dir='$O/val_col', by_color=True), dict(crops_table='$B/regions_val_${b}_ok.parquet', out_dir='$O/val', by_color=False)]
cfg = dict(ckpt='$CK', bucket=True, zoom=3, keep_p=0.05, cores=6, need_gpu_gb=16, hl_dim=float('$HL'), jobs=jobs)
mkrun.snapshot(run, name); print(mkrun.entry(run, name, 'ribbon', cfg, 'ribc_${TAG}.py'))
PY
)
say "entry $J"; bash /workspace/launch.sh $GPU "gpu-host-${GPU}" "$J" < /dev/null 2>&1 | tail -1 | cut -c1-100
wt() { until [ -e $O/$1/DONE ] || grep -q EXCEPTION $O/$1/ribbon.log 2>/dev/null; do sleep 10; done; say "$1: $(tail -1 $O/$1/ribbon.log | cut -c1-140)"; }
wt gt_col; wt gt
echo "== strand read, prob >= 0.3, exact-colour annotated crops"
CUDA_VISIBLE_DEVICES="" PMIN=0.3 taskset -c 30-37 /workspace/env/bin/python $B/union_test.py $O/gt_col $O/gt $B/crops.parquet 2>&1 | grep -v -i warn | cut -c1-260
wt val_col; wt val
if [ -n "${NEXT:-}" ]; then sleep 30; printf '%s\n' "$NEXT" >> $K/plan_gpu$GPU.txt; say "next training line appended to the GPU $GPU plan"; fi
MERGE_U=1 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_val.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_fvall $B/regions_val_${b}.parquet $O/val_col $R/$PR/pred_fvall $O/val > /dev/null 2>&1; say "val dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_val.log | tail -1 | cut -c1-330)"
PN=s20s_${PR%_cst} MEMBERS="$PR" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}.log 2>&1; say "pipeline: $(grep -h 'held-out CV\|tau=0.35\]' $W/logs/pipe_s20s_${PR%_cst}.log | cut -c1-170 | tr '\n' ' ')"
V=s20s_${PR%_cst} SUBP=$R/$PR/pred_fvall/_sub.parquet bash $B/rib_ctrl.sh > $W/logs/ribc_ctrl_${TAG}.log 2>&1; grep -v -i warn $W/logs/ribc_ctrl_${TAG}.log | grep -A 9 "fitted on the substituted" | cut -c1-240
say "RIBC CHAIN $TAG DONE"
