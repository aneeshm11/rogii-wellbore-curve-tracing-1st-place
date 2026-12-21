#!/usr/bin/env bash
# rep41.sh <trim> <name suffix> '<json of strip extras>'   mean score of the 33 new (x09) and 8 old (fusion) repeated-track scans, stroke-free
cd /workspace/rogii/work; X=/workspace/scratch/fx; D=/workspace/scratch/dup; Z=/workspace/scratch/fs/s52a_1/mval/d; T=$1; N=$2; E=$3
SP=$(/workspace/env/bin/python -I -c "
import json, sys
s = json.load(open('$X/repspec0.json'))['fix split']; s['strip'].update(json.loads(sys.argv[1])); print(json.dumps({'v': s}))" "$E")
rm -f $X/q33_$N.log $X/q8_$N.log
(RF_REP2=0.7 RF_MODE=${MODE:-all} RF_TRIM=$T RF_TRIMSIDE=left SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_fmask G1_TABLE=$X/km_x09_fmask.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/q33_$N.log timeout 500 bash cpu.sh 9 $X/rep_score.py $X/rep_x09.txt "$SP" $X/q33_$N.parquet) &
(RF_REP2=0.7 RF_MODE=${MODE:-all} RF_TRIM=$T RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/q8_$N.log timeout 300 bash cpu.sh 5 $X/rep_score.py $X/rep_b12.txt "$SP" $X/q8_$N.parquet) & wait
