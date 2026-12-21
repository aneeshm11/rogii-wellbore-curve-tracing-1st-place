#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx
for v in lobo sib sibq; do for m in x09 x06; do LOG=$X/pol/mis_${m}_$v.log bash cpu.sh 8 $X/pol/xmis.py $m $v & sleep 1.5; done; done; wait; for v in full fullq; do for m in x09 x06; do LOG=$X/pol/mis_${m}_$v.log bash cpu.sh 8 $X/pol/xmis.py $m $v & sleep 1.5; done; done; wait; echo "$(date -u +%H:%M:%S) XMIS DONE"
