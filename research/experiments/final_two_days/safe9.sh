#!/usr/bin/env bash
# stroke-free file: edges left out (plain cut) with the old and the new selector, official score on the 1,499 unseen wells
X=/workspace/scratch/fx
bash $X/x09dec.sh c_old25 "{\"strip\":{\"dir\":\"$X/strip_x09b\",\"thr\":0.25}}" 0 & sleep 2; bash $X/x09dec.sh c_new25 "{\"strip\":{\"dir\":\"$X/strip_x09cv\",\"thr\":0.25}}" 0 & sleep 2; bash $X/x09dec.sh c_new35 "{\"strip\":{\"dir\":\"$X/strip_x09cv\",\"thr\":0.35}}" 0 & wait; echo "$(date -u +%H:%M:%S) SAFE9 DONE"
