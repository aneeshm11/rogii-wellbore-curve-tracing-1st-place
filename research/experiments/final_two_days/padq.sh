#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_x1 STHR=0.2 THK=12
(DECX=',"sweep_pad":0.5' bash $X/krun4.sh PD05 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"sweep_pad":1.0' bash $X/krun4.sh PD10 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"sweep_pad":2.0' bash $X/krun4.sh PD20 0.02 0.18 8.5 0.5) & wait; echo "$(date -u +%H:%M:%S) PADQ DONE"
