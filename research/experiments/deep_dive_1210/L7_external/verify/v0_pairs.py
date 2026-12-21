"""Verify L7 F2/F3 paired numbers: compare analyst per-well files vs shared best15 baseline; recompute paired diffs independently."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
base = pd.read_parquet(D + "best15_f_0.35.parquet").s
f0 = pd.read_parquet(D + "L7_m2_f_0.35.parquet").s
print("n base", len(base), "n L7 f", len(f0), "max |diff| L7_m2_f vs best15:", float((base - f0.reindex(base.index)).abs().max()))
w = data.wells_table().set_index("id"); P = data.TEST_MODE_P
def rw(s):
    m = w["mode"].reindex(s.index); by = s.groupby(m).mean(); return sum(P[k]*by[k] for k in by.index)/sum(P[k] for k in by.index)
print("base plain %.4f rew %.4f" % (base.mean(), rw(base)))
for t in ["L7_m2_em_w_0p25", "L7_m2_em_w_0p5", "L7_m2_em_w_1p0", "L7_m2_em_wt_0p25", "L7_m4_xw_15"]:
    s = pd.read_parquet(D + t + "_0.35.parquet").s.reindex(base.index)
    d = (s - base)
    m = w["mode"].reindex(d.index); nm = m.value_counts(); wt = np.array([P[x]/nm[x] for x in m]); wt /= wt.sum()
    dm = float((d*wt).sum()); se = float(np.sqrt((wt**2*(d-dm)**2).sum()))
    # bootstrap CI over wells (plain)
    rng = np.random.default_rng(0); bs = [d.values[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    print(f"{t:18s} plain {s.mean():.4f} rew {rw(s):.4f} | d plain {d.mean()*100:+.3f} +- {d.std()/np.sqrt(len(d))*100:.3f} | d rew {dm*100:+.3f} +- {se*100:.3f} | boot95 [{np.quantile(bs,.025)*100:+.3f},{np.quantile(bs,.975)*100:+.3f}] | nonzero wells {(d.abs()>1e-9).sum()} better>0.002 {(d>0.002).sum()} worse {(d<-0.002).sum()}")
