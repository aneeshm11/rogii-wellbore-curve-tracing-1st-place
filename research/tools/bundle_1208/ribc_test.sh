# Test side of a colour specialist: strands on the predicted TEST regions (colour by colour + unfiltered) -> substituted
# test dump -> full single pipeline -> hybrid tables -> five-model fusion file.
# env: SPEC, TAG, GPU, HL (highlight strength), NAME (submission dir), WAITFOR (file that must exist before the GPU job starts, optional)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; K=/workspace/scratch/pkg; cd $W
SPEC=${SPEC:?}; TAG=${TAG:?}; BASE=${BASE:-d10_cst}; GPU=${GPU:?}; CK=$R/$SPEC/${CKPT:-final.pt}; O=$R/$SPEC/rib; PR=${BASE%_cst}${TAG}_cst; b=${BASE%_cst}; HL=${HL:-0}; NAME=${NAME:?}; UF=${UF:-}       # UF: directory of unfiltered partner strands on test (default: this model's own unfiltered pass)
say() { echo "$(date -u +%H:%M:%S) $*"; }
if [ -n "${WAITFOR:-}" ]; then until [ -e "$WAITFOR" ]; do sleep 20; done; sleep 40; fi
say "GPU $GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"
export CUDA_VISIBLE_DEVICES=""
J=$(/workspace/env/bin/python - <<PY
import sys, os
sys.path.insert(0, '$W/tools')
import mkrun
run = '$R/$SPEC'; name = 'xlib_ribt_${TAG}_$(date +%s)'
jobs = [dict(crops_table='$B/regions_test_${b}_ok.parquet', out_dir='$O/test_col', by_color=True)] + ([] if '$UF' else [dict(crops_table='$B/regions_test_${b}_ok.parquet', out_dir='$O/test', by_color=False)])
cfg = dict(ckpt='$CK', bucket=True, zoom=3, keep_p=0.05, cores=6, need_gpu_gb=16, hl_dim=float('$HL'), jobs=jobs)
mkrun.snapshot(run, name); print(mkrun.entry(run, name, 'ribbon', cfg, 'ribt_${TAG}.py'))
PY
)
say "entry $J"; bash /workspace/launch.sh $GPU "gpu-host-${GPU}" "$J" < /dev/null 2>&1 | tail -1 | cut -c1-100
wt() { until [ -e $O/$1/DONE ] || grep -q EXCEPTION $O/$1/ribbon.log 2>/dev/null; do sleep 10; done; say "$1: $(tail -1 $O/$1/ribbon.log | cut -c1-140)"; }
wt test_col; if [ -z "$UF" ]; then wt test; UF=$O/test; fi
MERGE_U=1 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_${TAG}_test.log bash cpu.sh 8 $B/rib_dump.py $R/$BASE/pred_ftest $B/regions_test_${b}.parquet $O/test_col $R/$PR/pred_ftest $UF > /dev/null 2>&1; say "test dump: $(grep -v -i warn $W/logs/ribc_dump_${TAG}_test.log | tail -1 | cut -c1-330)"
until [ -e $R/$PR/pred_fvall/DONE ]; do sleep 10; done
PN=s20s_${PR%_cst} MEMBERS="$PR" bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_s20s_${PR%_cst}_full.log 2>&1; say "single pipeline: $(tail -1 $W/logs/pipe_s20s_${PR%_cst}_full.log | cut -c1-120)"
CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s20s_${PR%_cst} $PR 2>&1 | grep -v -i warn
{ echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"; echo "${PR%_cst}h|$R/merged/s20s_${PR%_cst}/val|cands_s2h.parquet|s2|$R/merged/s20s_${PR%_cst}/test|cands_s2h.parquet|s2|2"; for m in s15s_d11 s15s_d12 s17s_e21 s17s_e22; do echo "$m|$R/merged/$m/val|cands_s2.parquet|s2|$R/merged/$m/test|cands_s2.parquet|s2|1"; done; } > $K/mf_$NAME.txt
NAME=$NAME MF=$K/mf_$NAME.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh; grep -E "^\[" $W/logs/fs_$NAME.log | cut -c1-200
say "RIBC TEST $TAG DONE -> /workspace/rogii/subs/$NAME"
