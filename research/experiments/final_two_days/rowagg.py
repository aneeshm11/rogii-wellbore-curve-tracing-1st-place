"""Aggregate the row diagnostic: hit rate of row centres / production strokes by row class, and a per-pair site table for the simulator."""
import sys, os, glob, numpy as np, pandas as pd
D = "/workspace/scratch/fx/rd"
P = pd.read_parquet(f"{D}/pairs.parquet")
P["key"] = P.ya.astype(str) + "_" + P.k.astype(str)
rows = []
for wid, g in P.groupby("id"):
    f = f"{D}/rows/{wid}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f)
    for key, pP, pidx in zip(g.key, g.P, g.index):
        n = len(z[key + "_r"])
        rows.append(pd.DataFrame(dict(pi=np.full(n, pidx, np.int32), w=z[key + "_w"], d=z[key + "_d"], xm=z[key + "_xm"], n4=z[key + "_n4"],
                                      n12=z[key + "_n12"], uw=z[key + "_uw"], hc=z[key + "_hc"], hs=z[key + "_hs"], z=z[key + "_z"],
                                      rp=z[key + "_rp"] if key + "_rp" in z.files else np.full(n, 254, np.uint8))))
R = pd.concat(rows, ignore_index=True)
R.to_parquet(f"{D}/rows_all.parquet")
print("rows", len(R), "pairs", R.pi.nunique())
R = R.join(P[["P", "R", "F", "N", "plen", "nrows", "nwin", "n_g", "n_p"]], on="pi")
R["wb"] = pd.cut(R.w, [-1, 3, 6, 12, 24, 48, 1e9], labels=["<=3", "3-6", "6-12", "12-24", "24-48", ">48"])
R["db"] = pd.cut(R.d, [-1, 15, 63, 1e9], labels=["<16", "16-63", ">=64"])
R["cb"] = np.where(R.n4 > 0, "crowd4", np.where(R.n12 > 0, "near12", "alone"))
R["pb"] = pd.cut(R.P, [-1, 0.7, 0.9, 0.98, 2], labels=["P<.7", ".7-.9", ".9-.98", ">=.98"])
print("\nrow-centre hit rate (rows of paired candidates), by width x crowding:")
print(R.pivot_table(index="wb", columns="cb", values="hc", aggfunc="mean", observed=True).round(4).to_string())
print("\nrow counts (millions):")
print((R.pivot_table(index="wb", columns="cb", values="hc", aggfunc="size", observed=True) / 1e6).round(2).to_string())
print("\nrow-centre hit rate by width x distance-to-end:")
print(R.pivot_table(index="wb", columns="db", values="hc", aggfunc="mean", observed=True).round(4).to_string())
print("\nproduction-stroke hit share (hs) by width x crowding (rows w > 3):")
print(R[R.w > 3].pivot_table(index="wb", columns="cb", values="hs", aggfunc="mean", observed=True).round(4).to_string())
print("\nwithin LOW-precision pairs (P < 0.9): centre hit rate by width x crowding, and row counts (k):")
L = R[R.P < 0.9]
print(L.pivot_table(index="wb", columns="cb", values="hc", aggfunc="mean", observed=True).round(4).to_string())
print((L.pivot_table(index="wb", columns="cb", values="hc", aggfunc="size", observed=True) / 1e3).round(0).to_string())
prod = (R.w > 3) & (R.d >= 16) & (R.xm >= 16)
print("\nproduction site rule: share of rows %.4f | centre hit %.4f | stroke hit share %.4f ; all rows centre hit %.4f" % (prod.mean(), R.hc[prod].mean(), R.hs[prod].mean(), R.hc.mean()))
for name, m in (("narrow alone d>=16", (R.w <= 3) & (R.n12 == 0) & (R.d >= 16)), ("narrow crowd4 d>=16", (R.w <= 3) & (R.n4 > 0) & (R.d >= 16)),
                ("any alone d>=16", (R.n12 == 0) & (R.d >= 16)), ("sweep alone d>=16", (R.w > 3) & (R.n12 == 0) & (R.d >= 16)),
                ("sweep crowd4", (R.w > 3) & (R.n4 > 0) & (R.d >= 16))):
    print(f"  {name:22s}: rows {m.mean():.4f} | centre hit {R.hc[m].mean():.4f} | in low-P pairs: rows {(m & (R.P < 0.9)).sum()/max(1,(R.P < 0.9).sum()):.4f} hit {R.hc[m & (R.P < 0.9)].mean():.4f}")
g = R.groupby("pi")
S = pd.DataFrame(dict(n_sites=prod.groupby(R.pi).sum(), n_rows=g.size(), hit_all=g.hc.mean()))
S["hit_sites_c"] = R.hc[prod].groupby(R.pi[prod]).mean(); S["hit_sites_s"] = R.hs[prod].groupby(R.pi[prod]).mean()
S = S.join(P)
print("\npairs:", len(S), "| with >= 10 production sites: %.4f" % (S.n_sites >= 10).mean(), "| no site at all: %.4f" % (S.n_sites == 0).mean())
for lab, m in (("all", S.P > -1), ("P<0.9", S.P < 0.9), ("P<0.7", S.P < 0.7)):
    s = S[m]
    print(f"  {lab:6s} n {len(s):6d} | sites>=10 {(s.n_sites >= 10).mean():.3f} | mean P {s.P.mean():.3f} | mean row hit {s.hit_all.mean():.3f} | mean stroke hit at sites {s.hit_sites_s.mean():.3f} | n_p mean {s.n_p.mean():.1f}")
S.to_parquet(f"{D}/pair_sites.parquet")
R["agr"] = np.where(R.rp >= 254, -1, R.rp & 15); R["npr"] = np.where(R.rp >= 254, -1, R.rp >> 4)
R["ab"] = np.where(R.rp == 255, "single", np.where(R.rp == 254, "none", np.where(R.npr == 0, "rep only", np.where(R.agr == R.npr, np.where(R.npr >= 4, "all agree (>=4)", "all agree (1-3)"), np.where(R.agr == 0, "none agree", "some agree")))))
print("\nMEMBER AGREEMENT: row-centre hit rate / rows (M), all pairs and low-precision pairs (P < 0.9):")
t = R.groupby("ab").agg(rows=("hc", "size"), hit=("hc", "mean"))
tl = R[R.P < 0.9].groupby("ab").agg(rows_lowP=("hc", "size"), hit_lowP=("hc", "mean"))
tt = t.join(tl); tt["rows"] = (tt.rows / 1e6).round(2); tt["rows_lowP"] = (tt.rows_lowP / 1e6).round(2)
print(tt.round(4).to_string())
print("\nby agreeing-member count (rows of multi-member clusters), hit rate all / low-P:")
m = R.rp < 254
print(R[m].groupby("agr").agg(rows=("hc", "size"), hit=("hc", "mean")).join(R[m & (R.P < 0.9)].groupby("agr").agg(rows_lowP=("hc", "size"), hit_lowP=("hc", "mean"))).round(4).to_string())
print("\nlow-P pairs, production sites only: hit by agreement class")
print(R[(R.P < 0.9) & prod].groupby("ab").agg(rows=("hs", "size"), stroke_hit=("hs", "mean")).round(4).to_string())
