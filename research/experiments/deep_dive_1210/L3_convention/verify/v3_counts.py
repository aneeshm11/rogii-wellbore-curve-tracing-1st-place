"""VERIFY L3-F9 counts: b12 / test family structure (family = W x mode; familiar = >= 20 training wells b01-b11)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
w = data.wells_table(); t = data.test_table()
tr = w[w.part != "b12"]; b12 = w[w.part == "b12"]
key = lambda d: d.W.astype(str) + "_" + d["mode"]
trc = key(tr).value_counts(); b12c = key(b12).value_counts()
b = b12.assign(fam=key(b12)); b["fam_tr"] = b.fam.map(trc).fillna(0).astype(int); b["nb12"] = b.fam.map(b12c)
fams3 = b12c[b12c >= 3]
print(f"train wells (b01-b11) {len(tr)} | b12 {len(b12)} | test {len(t)}")
print(f"b12 families with >= 3 wells: {len(fams3)} ({int(fams3.sum())} wells); unfamiliar among them: {[f for f in fams3.index if trc.get(f, 0) < 20]}")
print(f"b12 wells with >= 1 other b12 well of the family: {int((b.nb12 >= 2).sum())}, of them unfamiliar: {int(((b.nb12 >= 2) & (b.fam_tr < 20)).sum())}")
print(f"b12 unfamiliar share {np.mean(b.fam_tr < 20):.3f}")
tt = t.assign(fam=key(t)); tt["fam_tr"] = tt.fam.map(trc).fillna(0).astype(int); tt["nb12"] = tt.fam.map(b12c).fillna(0).astype(int)
print(f"test wells without a b12 family member: {int((tt.nb12 == 0).sum())}, of them unfamiliar: {int(((tt.nb12 == 0) & (tt.fam_tr < 20)).sum())}")
print(f"test unfamiliar share {np.mean(tt.fam_tr < 20):.3f}")
tu = tt[tt.fam_tr < 20].fam.value_counts()
print(f"test unfamiliar families with >= 3 test wells: {int((tu >= 3).sum())} ({int(tu[tu >= 3].sum())} wells)")
bins = [(0, 0), (1, 4), (5, 19), (20, 99), (100, 10 ** 9)]
s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
for lo, hi in bins:
    mb = (b.fam_tr >= lo) & (b.fam_tr <= hi); mt = (tt.fam_tr >= lo) & (tt.fam_tr <= hi)
    print(f"  train-family size {lo}-{hi}: b12 wells {int(mb.sum())} best15 {s.reindex(b.id[mb]).mean():.3f} | test share {mt.mean() * 100:.1f} %")
# how many test wells share a W x mode family with >= 1 OTHER test well (transductive pool), unfamiliar
tc = tt.fam.value_counts(); tt["ntest"] = tt.fam.map(tc)
print(f"unfamiliar test wells with >= 1 other test well of the family: {int(((tt.fam_tr < 20) & (tt.ntest >= 2)).sum())} / {int((tt.fam_tr < 20).sum())}")
