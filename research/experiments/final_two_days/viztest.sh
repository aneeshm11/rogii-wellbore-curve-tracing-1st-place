#!/usr/bin/env bash
# viztest.sh <png> <cols> <rows> ids...   our stroke-free curves of the present test frame
cd /workspace/rogii/work; F=/workspace/scratch/fs; D=/workspace/scratch/dup; X=/workspace/scratch/fx; Z=$F/s52a_1_t/mtest/d; O=$1; C=$2; H=$3; shift 3
SP='{"repfix":true,"strip":{"dir":"'$X'/strip_n0.4_t","thr":0.15,"mode":"comb","m":6,"lim":46'${STX:-}'},"altl":{"dir":"'$X'/alt_accr_t","pad":8},"jl":{"dir":"'$X'/join_p2_t","thr":0.4},"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":0,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
WL=${WLT:-$D/wells_test_26.txt}; export RF_REP2=0.7 ALTDIR=$X/alt12_t ALT_SKIP=$WL RF_ONLY=$WL RF_MODE=all RF_TRIM=${RTRIM:-30} RF_TRIMSIDE=left BT_FIX_PRED=${FXP:-$D/fix26} BT_FIX_TABLE=${FXT:-$D/fix26_test.parquet} BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
rm -f $X/viztest.log; LOG=$X/viztest.log timeout 300 bash cpu.sh 8 $X/viz_test.py $O $C $H "$SP" "$@"; grep -v -i warn $X/viztest.log | tail -n 3 | cut -c1-400
