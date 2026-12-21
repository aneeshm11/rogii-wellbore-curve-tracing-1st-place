#!/usr/bin/env bash
# after var_wide2: recall-oriented decoding combined with the byte-efficient strokes (precision is now bought by the strokes)
cd /workspace/rogii/work
until [ $(grep -c "vertices/well" /workspace/scratch/g1/var_wide2.log 2>/dev/null) -ge 5 ]; do sleep 10; done
B='"kind":"infl","rows":"sweep","K":1.5,"dend":16,"xmargin":16,"a_mode":"aw","a_max":8,"auto_K":true,"pick":"widest","dot_len":200,"stroke_nd":0'
SPECS="[{\"tag\":\"wW15_jump4k\",$B,\"dec\":{\"max_jump\":4000.0}},{\"tag\":\"wW15_gap8\",$B,\"dec\":{\"max_gap\":8}},{\"tag\":\"wW15_jump4k_gap8\",$B,\"dec\":{\"max_jump\":4000.0,\"max_gap\":8}},{\"tag\":\"b_jump4k\",\"kind\":\"base\",\"dec\":{\"max_jump\":4000.0}}]"
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/g1/var_recall.log bash cpu.sh 8 /workspace/scratch/g1/variants_g1.py "$SPECS"
