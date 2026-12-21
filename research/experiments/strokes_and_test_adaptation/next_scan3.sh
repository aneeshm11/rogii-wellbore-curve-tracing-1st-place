#!/usr/bin/env bash
# after var_k45: weight-aware stroke allocation (K scaled by (29 / windows of the well)^wgam, optionally by the window's curve count)
cd /workspace/rogii/work
until [ $(grep -c "vertices/well" /workspace/scratch/g1/var_k45.log 2>/dev/null) -ge 3 ]; do sleep 10; done
J='"dec":{"max_jump":256.0,"max_gap":8}'; B='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000'
SPECS="[{\"tag\":\"WA_g05_K3\",$B,\"K\":3,\"wgam\":0.5,$J},{\"tag\":\"WA_g10_K3\",$B,\"K\":3,\"wgam\":1.0,$J},{\"tag\":\"WA_g10_K45\",$B,\"K\":4.5,\"wgam\":1.0,$J},{\"tag\":\"WA_g10_d05_K45\",$B,\"K\":4.5,\"wgam\":1.0,\"wdel\":0.5,$J},{\"tag\":\"WA_g15_K6\",$B,\"K\":6,\"wgam\":1.5,\"f_lo\":0.1,\"f_hi\":6.0,$J}]"
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/g1/var_wa.log bash cpu.sh 8 /workspace/scratch/g1/variants_g1.py "$SPECS"
