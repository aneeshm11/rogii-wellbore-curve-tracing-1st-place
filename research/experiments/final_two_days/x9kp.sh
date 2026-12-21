#!/usr/bin/env bash
X=/workspace/scratch/fx; bash $X/x09split.sh x9k_p25 strip_x09cvp 0.25 6 & sleep 2; bash $X/x09split.sh x9k_p20 strip_x09cvp 0.2 6 & wait; echo "$(date -u +%H:%M:%S) X9KP DONE"
