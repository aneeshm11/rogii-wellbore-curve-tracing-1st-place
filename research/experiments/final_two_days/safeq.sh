#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; D=/workspace/scratch/dup
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
R() { echo "\"repfix\":true,\"strip\":{\"dir\":\"$X/$1\",\"thr\":$2},\"flip\":{\"r\":0.4},\"altl\":{\"dir\":\"$X/alt_acc0r\",\"pad\":8},\"jl\":{\"dir\":\"$X/join_p2\",\"thr\":0.5}"; }
bash $X/fgo.sh SF_old "$(R strip_pw 0.25)" 0 & sleep 2; bash $X/fgo.sh SF_n25 "$(R strip_y1 0.25)" 0 & sleep 2; bash $X/fgo.sh SF_n35 "$(R strip_y1 0.35)" 0 & wait; echo "$(date -u +%H:%M:%S) SAFEQ DONE"
