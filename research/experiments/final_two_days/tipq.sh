#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_x1 STHR=0.2 THK=12
(DECX=',"tip":1.0' bash $X/krun4.sh TP10 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"tip":2.0' bash $X/krun4.sh TP20 0.02 0.18 8.5 0.5) & sleep 2; (DECX=',"tip":3.0' bash $X/krun4.sh TP30 0.02 0.18 8.5 0.5) & wait; echo "$(date -u +%H:%M:%S) TIPQ DONE"
