# GPU part of the test side: colour-by-colour strands on the predicted TEST regions (one job, one card).
# env: SPEC, TAG, GPU, HL, WAITFOR (file that must exist before the job is submitted)
set -uo pipefail
W=/workspace/rogii/work; B=/workspace/scratch/bundle; R=$W/runs; cd $W
SPEC=${SPEC:?}; TAG=${TAG:?}; GPU=${GPU:?}; CK=$R/$SPEC/${CKPT:-final.pt}; O=$R/$SPEC/rib; HL=${HL:-0}
say() { echo "$(date -u +%H:%M:%S) $*"; }
if [ -n "${WAITFOR:-}" ]; then until [ -e "$WAITFOR" ]; do sleep 15; done; sleep 45; fi
say "GPU $GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"
export CUDA_VISIBLE_DEVICES=""
J=$(/workspace/env/bin/python - <<PY
import sys, os
sys.path.insert(0, '$W/tools')
import mkrun
run = '$R/$SPEC'; name = 'xlib_ribt_${TAG}_$(date +%s)'
cfg = dict(ckpt='$CK', bucket=True, zoom=3, keep_p=0.05, cores=6, need_gpu_gb=16, hl_dim=float('$HL'), by_color=True, crops_table='$B/regions_test_d10_ok.parquet', out_dir='$O/test_col')
mkrun.snapshot(run, name); print(mkrun.entry(run, name, 'ribbon', cfg, 'ribt_${TAG}.py'))
PY
)
say "entry $J"; bash /workspace/launch.sh $GPU "gpu-host-${GPU}" "$J" < /dev/null 2>&1 | tail -1 | cut -c1-100
until [ -e $O/test_col/DONE ] || grep -q EXCEPTION $O/test_col/ribbon.log 2>/dev/null; do sleep 10; done; say "test_col: $(tail -1 $O/test_col/ribbon.log | cut -c1-140)"
say "GPU TEST PART $TAG DONE"
