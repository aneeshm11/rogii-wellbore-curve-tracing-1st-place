#!/usr/bin/env bash
# version C: as version B + x03's unseen test-like wells, 1,600 trees; independent steps side by side (run_nb_par.py)
X=/workspace/scratch/fx; R=/workspace/scratch/repro_run; T=$R/final_s95c; P=/workspace/env/bin/python; cd /workspace/scratch/repro_tools
until grep -q "POOL C DONE" $X/x03_short.out 2>/dev/null; do sleep 2; done; [ $(ls $X/pools/c/*.parquet | wc -l) -ge 66 ] || { echo "pooled model C incomplete"; exit 1; }
ART_NAME=artifacts_s92 SPLIT_CUT=0.2 WX=1 KFILE=${KF:-8.5} WGAM=0.5 THK=6.5 SHARE=0.85 POOLCFG='{"trees": 1600, "kw": {"eta": 0.02}}' $P make_s95.py final_s95c x09 x06 x03 2>&1 | grep -v -i warn | tail -n 2 | cut -c1-200
bash prep_quick.sh final_s95c; M=/workspace/rogii/work/runs/merged/x03/new; mkdir -p $T/work/runs/merged/x03/new; find $M -maxdepth 1 -name "*.npz" -print0 | xargs -0 -n 200 cp -l -t $T/work/runs/merged/x03/new 2>/dev/null; cp $M/cands.parquet $T/work/runs/merged/x03/new/; touch $T/work/runs/merged/x03/new/DONE
mkdir -p $T/tmp/fx/pool; cp $X/pools/c/*.parquet $X/pools/c/pooled_0.ubj $T/tmp/fx/pool/; rm -rf $T/tmp/fx/strip_tab_x09; cp -r $R/final_s92/tmp/fx/strip_tab_x09 $T/tmp/fx/strip_tab_x09; echo "$(date -u +%H:%M:%S) version C prepared"
export QUICK_X09=1; sed 's#run_nb.py#run_nb_par.py#' launch_final_s95c.sh > launch_quick_s95c.sh; bash launch_quick_s95c.sh > $R/final_s95c.log 2>&1; echo "$(date -u +%H:%M:%S) version C finished: $(tail -1 $R/final_s95c.log | cut -c1-100)"
