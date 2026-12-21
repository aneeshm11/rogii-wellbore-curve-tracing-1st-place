#!/usr/bin/env bash
# dress rehearsal (version A): pooled model with x09's wells from the GPU (pools/r1), then the notebook with the finished steps of final_s92
X=/workspace/scratch/fx; R=/workspace/scratch/repro_run; T=$R/final_s95a
until grep -qE "POOL JOB DONE|FAILED" $X/pools/r1.log; do sleep 2; done
nohup bash /workspace/launch.sh 2 "gpu-host-2" /workspace/rogii/work/runs/gbst/r1all.py > /workspace/scratch/gpu2/qsub_r1all.out 2>&1 &
until grep -qE "POOL JOB DONE|FAILED" $X/pools/r1all.log 2>/dev/null; do sleep 2; done; grep -q FAILED $X/pools/r1all.log && { echo "pooled model failed"; exit 1; }
mkdir -p $T/tmp/fx/pool; cp $X/pools/r1/*.parquet $X/pools/r1/pooled_0.ubj $T/tmp/fx/pool/; rm -rf $T/tmp/fx/strip_tab_x09; cp -r $R/final_s92/tmp/fx/strip_tab_x09 $T/tmp/fx/strip_tab_x09
export QUICK_X09=1; sed 's#run_nb.py#run_nb_quick.py#' /workspace/scratch/repro_tools/launch_final_s95a.sh > /workspace/scratch/repro_tools/launch_quick_s95a.sh
bash /workspace/scratch/repro_tools/launch_quick_s95a.sh > $R/final_s95a.log 2>&1
