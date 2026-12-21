X=/workspace/scratch/fx; D=/workspace/scratch/dup
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
bash $X/fgo.sh PF_old '"repfix":true' 0 | grep -o "^[A-Za-z0-9_]* *mean [0-9.]* rew [0-9.]* | bw[^|]*\|pairs [0-9.]* missed [0-9.]* spurious [0-9.]*" | paste -sd' '
