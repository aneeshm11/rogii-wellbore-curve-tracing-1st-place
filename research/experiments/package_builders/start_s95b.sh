#!/usr/bin/env bash
# version B: pooled keep / drop model with the unseen wells of x09 (b09-b11) and x06 (b06-b08); finished steps of final_s92 are re-used
X=/workspace/scratch/fx; R=/workspace/scratch/repro_run; T=$R/final_s95b; P=/workspace/env/bin/python; cd /workspace/scratch/repro_tools
until grep -q "POOL B2 DONE" $X/pools/b2.out 2>/dev/null; do sleep 2; done; [ $(ls $X/pools/b2/*.parquet | wc -l) -ge 66 ] || { echo "pooled model B incomplete"; exit 1; }
ART_NAME=artifacts_s92 SPLIT_CUT=0.2 WX=1 KFILE=8.5 WGAM=0.5 THK=6.5 SHARE=0.75 $P make_s95.py final_s95b x09 x06 2>&1 | grep -v -i warn | tail -n 2 | cut -c1-200
bash prep_quick.sh final_s95b; mkdir -p $T/tmp/fx/pool; cp $X/pools/b2/*.parquet $X/pools/b2/pooled_0.ubj $T/tmp/fx/pool/; rm -rf $T/tmp/fx/strip_tab_x09; cp -r $R/final_s92/tmp/fx/strip_tab_x09 $T/tmp/fx/strip_tab_x09; echo "$(date -u +%H:%M:%S) version B prepared"
export QUICK_X09=1; sed 's#run_nb.py#run_nb_quick.py#' launch_final_s95b.sh > launch_quick_s95b.sh; bash launch_quick_s95b.sh > $R/final_s95b.log 2>&1; echo "$(date -u +%H:%M:%S) version B finished: $(tail -1 $R/final_s95b.log | cut -c1-100)"
