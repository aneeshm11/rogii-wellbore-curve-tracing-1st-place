#!/usr/bin/env bash
# x09dec2.sh <tag> '<json of spec overrides>' <K>   official score of x09's 1,499 unseen wells, keep scores of its own cross-validated model (fs/x09_own)
cd /workspace/rogii/work; X=/workspace/scratch/fx
SPEC=$(/workspace/env/bin/python -I - "$1" "$2" "$3" <<'PY'
import sys, json
tag, o, k = sys.argv[1], json.loads(sys.argv[2]), float(sys.argv[3])
s = dict(tag=tag, kind="infl", rows="sweep", dend=16, xmargin=16, a_mode="aw", a_max=16, auto_K=True, pick="widest", dot_len=400, stroke_nd=0, max_dot=2000, K=k, wgam=0.5, dec=dict(max_jump=256.0, max_gap=8))
d = o.pop("dec", {}); s.update(o); s["dec"].update(d); print(json.dumps([s]))
PY
)
SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_own G1_TABLE=$X/km_x09_own.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/xe_$1.log bash cpu.sh 9 $X/fastscore.py "$SPEC"; grep -v -i warn $X/xe_$1.log | tail -1 | cut -c1-60
