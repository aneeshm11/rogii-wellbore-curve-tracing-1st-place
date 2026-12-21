# krun.sh <tag> <c0> <top> <K> <wgam> [extra json]   present best with stroke settings: price per vertex, share of rows, strokes per curve length, well-size exponent
X=/workspace/scratch/fx; D=/workspace/scratch/dup
R="\"repfix\":true,\"altl\":{\"dir\":\"$X/alt_accr\",\"pad\":8},\"jl\":{\"dir\":\"$X/join_p2\",\"thr\":0.4},\"th\":{\"feat\":\"$X/th_val\",\"p\":\"$X/th_p\",\"K\":${THK:-6.5},\"top\":${THT:-0.12}${THX:-}},\"rk\":{\"feat\":\"$X/rk_val0\",\"p\":[\"$X/rk2A/o0\",\"$X/rk2A/o1\",\"$X/rk2A/o2\"],\"c0\":$2,\"top\":$3${RKX:-}},\"strip\":{\"dir\":\"$X/${SDIR:-strip_n0.4}\",\"thr\":${STHR:-0.15},\"mode\":\"comb\",\"m\":6,\"lim\":46}${6:-}"
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
sed "s/\\\\\"wgam\\\\\":1.0/\\\\\"wgam\\\\\":$5/" $X/fgo.sh > $X/fgo_$1.sh; bash $X/fgo_$1.sh $1 "$R" $4 | cut -c1-330; rm -f $X/fgo_$1.sh
