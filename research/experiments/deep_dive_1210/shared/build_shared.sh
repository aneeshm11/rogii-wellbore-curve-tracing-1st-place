# Shared artifacts for the 12-10 deep dive: the CURRENT best pipeline (submission 15 = s24_fuse5g: five-model fusion
# d10(bundle-treated, hybrid) : d11 : d12 : g31 : e22 = 2:1:1:1:1, geometry of the first member) as labelled tables.
set -uo pipefail
W=/workspace/rogii/work; S=/workspace/scratch/diag/shared; Z=/workspace/scratch/fs/s24_fuse5g; cd $W
OLD='{"wide":4.0,"sx":0,"sy":0}'
say() { echo "$(date -u +%H:%M:%S) $*"; }
for side in val test; do
  D=$S/best_$side; mkdir -p $D
  for f in $Z/m$side/d/*.npz; do ln -sf $f $D/$(basename $f); done
  say "$side: $(ls $D/*.npz | wc -l) dump links"
done
# fused score of every cluster (rule of submission 15); held-out without fill (fill changes nothing on b12), test with fill
FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$S/fuse_val.log bash cpu.sh 8 tools/fuse_eval.py $S/best_val '{"fused":[2,1,1,1,1]}'
cp -p $Z/mtest/d/fusedf.parquet $S/best_test/fused_fill.parquet; cp -p $Z/mtest/d/fused.parquet $S/best_test/fused.parquet
say "fused tables: $(tail -1 $S/fuse_val.log | cut -c1-150)"
# candidate tables (features; labels on held-out) exactly as the pipelines build them
for side in val test; do
  D=$S/best_$side
  for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" FAM_SET=all LOG=$S/t_${side}_p$i.log bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
  MIN_PROB=0 DEC_JSON="$OLD" FAM_SET=all LOG=$S/t_${side}.log bash cpu.sh 2 tools/stage2.py tmerge $D 3
  say "$side table: $(grep -v -i warn $S/t_${side}.log | tail -1 | cut -c1-170)"
done
/workspace/env/bin/python -I - <<PY
import pandas as pd
S = '$S'
for side, fz in (('val', 'fused.parquet'), ('test', 'fused_fill.parquet')):
    t = pd.read_parquet(f'{S}/best_{side}/cands.parquet'); f = pd.read_parquet(f'{S}/best_{side}/{fz}')
    m = t.merge(f, on=['id', 'ya', 'k'], how='left', validate='one_to_one'); assert m.f.notna().all(), (side, int(m.f.isna().sum()))
    m.to_parquet(f'{S}/best_{side}_table.parquet'); print(side, 'labelled table' if side == 'val' else 'table', m.shape, '| f >= 0.35:', int((m.f >= 0.35).sum()))
PY
say "SHARED DONE"
