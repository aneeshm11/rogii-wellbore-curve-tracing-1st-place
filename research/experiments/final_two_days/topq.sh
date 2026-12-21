#!/usr/bin/env bash
X=/workspace/scratch/fx; E='{"rep":1,"rep_pad":28}'
(RF_TOP=0 bash $X/rep41.sh 0 c0 "$E"; RF_TAU2=0.9 bash $X/rep41.sh 0 c9 "$E") > /dev/null 2>&1 & (RF_TOP=1 bash $X/rep41.sh 0 c1 "$E"; RF_TAU2=0.7 bash $X/rep41.sh 0 c7 "$E") > /dev/null 2>&1 & (RF_TOP=2 bash $X/rep41.sh 0 c2 "$E"; RF_TAU2=0.97 bash $X/rep41.sh 0 c97 "$E") > /dev/null 2>&1 & wait; echo "$(date -u +%H:%M:%S) TOPQ DONE"
