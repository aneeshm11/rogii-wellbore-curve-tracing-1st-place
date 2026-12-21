# source this: environment and spec ($X/spec84.json) of the s84 method on the 415 held-out wells
X=/workspace/scratch/fx; D=/workspace/scratch/dup; Z=/workspace/scratch/fs/s52a_1/mval/d
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
export G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
cat > $X/spec84.json <<JS
{"tag":"spec84","repfix":true,"altl":{"dir":"$X/alt_accr","pad":8},"jl":{"dir":"$X/join_p2","thr":0.4},"th":{"feat":"$X/th_val","p":"$X/th_p","K":6.5,"top":0.12},"rk":{"feat":"$X/rk_val0","p":["$X/rk2A/o0","$X/rk2A/o1","$X/rk2A/o2"],"c0":0.02,"top":0.18},"strip":{"dir":"$X/strip_x1","thr":0.2,"mode":"comb","m":6,"lim":46},"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":8.5,"wgam":0.5,"dec":{"max_jump":256.0,"max_gap":8}}
JS
