#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_x1 STHR=0.2 THK=12
(DECX=',"tau":0.3' bash $X/krun4.sh U30 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"tau":0.25' bash $X/krun4.sh U25 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"tau":0.35' bash $X/krun4.sh U35 0.02 0.18 8.5 0.5) & wait
(DECX=',"tau":0.4' bash $X/krun4.sh U40 0.02 0.18 8.5 0.5) & wait; echo "$(date -u +%H:%M:%S) TAUQ DONE"
