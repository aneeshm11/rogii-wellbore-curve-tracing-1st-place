#!/usr/bin/env bash
# bash nbscore.sh <run folder name> <tag> <K> <THK> [split threshold] [keep threshold]   official held-out score (b12) of the frame and selectors that a notebook run produced
cd /workspace/rogii/work
X=/workspace/scratch/fx; D=/workspace/scratch/dup
T=/workspace/scratch/repro_run/$1/tmp; FX=$T/fx; A=$T/fs/s52a_1_t/mval/d; B=$T/fs/s24_fuse5g/mval/d
TAG=$2; K=$3; THK=$4; CUT=${5:-0.2}; TAU=${6:-0.35}
SPEC=$(/workspace/env/bin/python -I - "$FX" "$TAG" "$K" "$THK" "$CUT" "$TAU" <<'PY'
import sys, json
fx, tag, k, thk, cut, tau = sys.argv[1:7]
s = dict(tag=tag, repfix=True, altl=dict(dir=f"{fx}/alt_acc", pad=8), jl=dict(dir=f"{fx}/join_p", thr=0.4), strip=dict(dir=f"{fx}/split_p", thr=float(cut), mode="comb", m=6, lim=46),
         kind="infl", rows="sweep", dend=16, xmargin=16, a_mode="aw", a_max=16, auto_K=True, pick="widest", dot_len=400, stroke_nd=0, max_dot=2000, K=float(k), wgam=0.5, dec=dict(max_jump=256.0, max_gap=8, tau=float(tau)))
if float(k) > 0:
    s["th"] = dict(feat=f"{fx}/th_val", p=f"{fx}/th_p", K=float(thk), top=0.12)
    s["rk"] = dict(feat=f"{fx}/rk_val", p=[f"{fx}/rk/o{o}" for o in range(3)], c0=0.02, top=0.18)
print(json.dumps([s]))
PY
)
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
export G1_PRED=$B G1_TABLE=$B/fused.parquet G1_COL=f G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$A G1_ALT_TABLE=$A/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
export LOG=$X/nb_$TAG.log
timeout 560 bash cpu.sh 9 $X/fastscore.py "$SPEC"
grep -v -i warn $LOG | tail -1 | cut -c1-330
