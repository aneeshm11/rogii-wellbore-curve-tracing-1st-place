#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; S=/workspace/rogii/subs
LOG=$X/viz96a.log bash cpu.sh 2 $X/viz_sub.py $X/viz/s96_a.png 420 $S/s84_x09/submission.csv.zip $S/s96_pool/submission.csv.zip 57a82fd1 c4240d4c 8e2f55b4 22c4b87a & sleep 1
LOG=$X/viz96b.log bash cpu.sh 2 $X/viz_sub.py $X/viz/s96_b.png 420 $S/s84_x09/submission.csv.zip $S/s96_pool/submission.csv.zip c6be6231 c160318c 814deb21 36bab946 & wait; echo "$(date -u +%H:%M:%S) VIZ96 DONE"
