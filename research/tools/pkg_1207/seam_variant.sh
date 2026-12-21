# held-out variant of the seam cut: env RUN, CMIN (classifier threshold), SUF (name suffix), FULLW=1 (seams supported by >= 2 events cut the whole width)
cd /workspace/rogii/work; W=/workspace/rogii/work; G=/workspace/scratch/geo; R=$W/runs; C=${RUN%_cst}${SUF}_cst
CUT=$G/seamP_${RUN}_val_p_cuts.parquet
if [ "${FULLW:-0}" = "1" ]; then
  CUDA_VISIBLE_DEVICES="" taskset -c 40-43 /workspace/env/bin/python -I - "$CUT" "$G/seamP_${RUN}_val_cuts_fw${CMIN}.parquet" "$CMIN" <<'PY'
import sys, numpy as np, pandas as pd
src, dst, cmin = sys.argv[1], sys.argv[2], float(sys.argv[3])
c = pd.read_parquet(src); k = c[c.score >= cmin].copy(); out = [k]
for wid, g in k.groupby('id'):
    ys = np.sort(g.y.values); grp = np.r_[0, np.cumsum(np.diff(ys) > 40)]
    for q in np.unique(grp):
        m = ys[grp == q]
        if len(m) >= 2: out.append(pd.DataFrame({'id': [wid], 'y': [float(np.median(m))], 'x0': [-1e6], 'x1': [1e6], 'score': [1.0], 'label': [-2]}))
o = pd.concat(out, ignore_index=True); o.to_parquet(dst); print('cuts', len(k), '+ full-width seam rows', int((o.label == -2).sum()), 'in', o[o.label == -2].id.nunique(), 'wells')
PY
  CUT=$G/seamP_${RUN}_val_cuts_fw${CMIN}.parquet
fi
rm -rf $R/$C; mkdir -p $R/$C
LOG=$W/logs/seamP_cut_${RUN}${SUF}_val.log bash cpu.sh 8 $G/cut_dump.py $R/$RUN/pred_fvall $CUT $R/$C/pred_fvall $CMIN
echo "$(date -u +%H:%M:%S) $SUF cut dump: $(grep -v -i warn $W/logs/seamP_cut_${RUN}${SUF}_val.log | tail -1 | cut -c1-200)"
PN=chk1_${C%_cst} MEMBERS="$C" ONLYVAL=1 bash /workspace/scratch/pkg/pipe_genN.sh
