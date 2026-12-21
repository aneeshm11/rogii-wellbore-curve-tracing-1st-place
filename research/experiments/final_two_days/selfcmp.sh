#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; D=/workspace/scratch/dup; F=/workspace/scratch/fs; Z=$F/s52a_1/mval/d; ZT=$F/s52a_1_t/mtest/d
mk() { # $1 = suffix of the test-side folders
/workspace/env/bin/python -I - "$1" <<'PY'
import sys, json
t = sys.argv[1]; X = "/workspace/scratch/fx"; J = {"dir": f"{X}/join_p2{t}", "thr": .5}; A = {"dir": f"{X}/alt_acc0r{t}", "pad": 8}; S = {"dir": f"{X}/strip_pw{t}", "thr": .25}
b = dict(kind="infl", rows="sweep", dend=16, xmargin=16, a_mode="aw", a_max=16, auto_K=True, pick="widest", dot_len=400, stroke_nd=0, max_dot=2000, K=0, wgam=1.0); d1, d2 = dict(max_jump=64.0, max_gap=2), dict(max_jump=256.0, max_gap=8)
print(json.dumps([dict(b, tag="base", dec=d1), dict(b, tag="short joins", dec=d2), dict(b, tag="long joins", dec=d2, jl=J), dict(b, tag="fill", dec=d2, jl=J, altl=A), dict(b, tag="strips", dec=d2, jl=J, altl=A, strip=S), dict(b, tag="single copy", dec=d2, jl=J, altl=A, strip=S, repfix=True)]))
PY
}
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
(G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f LOG=$X/sc_v.log timeout 900 bash cpu.sh 9 $X/selfcmp.py val "$(mk "")" $X/selfcmp_val.parquet 0/1) &
for i in 0 1 2; do (ALTDIR=$X/alt12_t ALT_SKIP=$D/wells_test_26.txt RF_ONLY=$D/wells_test_26.txt BT_FIX_PRED=$D/fix26 BT_FIX_TABLE=$D/fix26_test.parquet BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$ZT BT_ALT_TABLE=$ZT/fusedf.parquet BT_ALT_COL=f LOG=$X/sc_t$i.log timeout 900 bash cpu.sh 9 $X/selfcmp.py test "$(mk _t)" $X/selfcmp_test.parquet $i/3) & sleep 1; done; wait; echo "$(date -u +%H:%M:%S) SELFCMP DONE"
