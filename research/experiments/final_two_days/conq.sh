#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_x1 STHR=0.2
(RKX=',"con":0.5' bash $X/krun4.sh CN50 0.02 0.18 8.5 0.5) & sleep 2
(RKX=',"con":0.5,"ctop":0.36' bash $X/krun4.sh CN50w 0.02 0.18 8.5 0.5) & sleep 2
(RKX=',"con":0.34,"ctop":0.36' bash $X/krun4.sh CN34w 0.02 0.18 8.5 0.5) & sleep 2
(RKX=',"con":0.5,"ctop":0.36,"cworst":1' bash $X/krun4.sh CN50bad 0.02 0.18 8.5 0.5) & wait; echo "$(date -u +%H:%M:%S) CONQ DONE"
