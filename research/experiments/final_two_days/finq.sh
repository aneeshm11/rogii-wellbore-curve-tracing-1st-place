#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_y1 STHR=0.2
(THK=15 bash $X/krun4.sh Y15_82 0.02 0.18 8.2 0.5) & sleep 2; (THK=20 bash $X/krun4.sh Y20_80 0.02 0.18 8.0 0.5) & sleep 2; (THK=12 bash $X/krun4.sh Y12_83 0.02 0.18 8.3 0.5) & wait; echo "$(date -u +%H:%M:%S) FINQ DONE"
