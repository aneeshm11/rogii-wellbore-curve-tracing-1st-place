#!/usr/bin/env bash
cd /workspace/rogii/work
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/g1/dc/decomp.log bash cpu.sh 8 /workspace/scratch/g1/decomp.py '{"tag":"WA37_j512","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.7,"wgam":1.0,"dec":{"max_jump":512.0,"max_gap":8}}' /workspace/scratch/g1/dc/s33
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/g1/dc/decomp.log bash cpu.sh 8 /workspace/scratch/g1/decomp.py '{"tag":"base","kind":"base"}' /workspace/scratch/g1/dc/base
echo DONE >> /workspace/scratch/g1/dc/decomp.log
