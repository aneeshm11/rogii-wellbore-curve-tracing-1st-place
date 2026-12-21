# cbrun.sh <tag> <thr> <m> <lim> [strip dir]   split treatment in the full method with strokes
X=/workspace/scratch/fx; D=/workspace/scratch/dup; R="\"repfix\":true,\"altl\":{\"dir\":\"$X/alt_accr\",\"pad\":8},\"jl\":{\"dir\":\"$X/join_p2\",\"thr\":0.4},\"th\":{\"feat\":\"$X/th_val\",\"p\":\"$X/th_p\",\"K\":6.5,\"top\":0.12},\"rk\":{\"feat\":\"$X/rk_val0\",\"p\":[\"$X/rk2A/o0\",\"$X/rk2A/o1\",\"$X/rk2A/o2\"],\"c0\":0.02,\"top\":0.18}"
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
bash $X/fgo.sh $1 "$R,\"strip\":{\"dir\":\"${5:-$X/strip_pw}\",\"thr\":$2,\"mode\":\"comb\",\"m\":$3,\"lim\":$4${EXTRAJ:-}}" 6.5 | cut -c1-200
