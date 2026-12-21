#!/usr/bin/env bash
# rep41b.sh <name suffix> '<json merged into the spec>'   mean score of the 33 + 8 repeated-track scans (stroke-free), split at the copy borders, other spec fields free
cd /workspace/rogii/work; X=/workspace/scratch/fx; D=/workspace/scratch/dup; Z=/workspace/scratch/fs/s52a_1/mval/d; N=$1; E=$2
SP=$(/workspace/env/bin/python -I -c "
import json, sys
s = json.load(open('$X/repspec0.json'))['fix split']; s['strip'].update(rep=1, rep_pad=28); o = json.loads(sys.argv[1]); s['dec'].update(o.pop('dec', {})); s.update(o); print(json.dumps({'v': s}))" "$E")
(RF_REP2=0.7 RF_MODE=all RF_TRIM=0 RF_TRIMSIDE=left SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_fmask G1_TABLE=$X/km_x09_fmask.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/q33_$N.log timeout 500 bash cpu.sh 9 $X/rep_score.py $X/rep_x09.txt "$SP" $X/q33_$N.parquet) &
(RF_REP2=0.7 RF_MODE=all RF_TRIM=0 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/q8_$N.log timeout 300 bash cpu.sh 5 $X/rep_score.py $X/rep_b12.txt "$SP" $X/q8_$N.parquet) & wait
