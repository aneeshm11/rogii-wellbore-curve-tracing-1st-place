import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/fx")
import sim
X = "/workspace/scratch/fx"
P, R = sim.P, sim.R
prod = (R.w.values > 3) & (R.d.values >= 16) & (R.xm.values >= 16)
P2, F2, sp = sim.run(prod, R.hs.values, 3.5, "production rule K3.5 (simulated)")
A = pd.read_parquet(f"{X}/dc_k35_pairs.parquet").rename(columns={"P": "Pa", "R": "Ra", "F": "Fa", "plen": "Na"})
B = pd.read_parquet(f"{X}/dc_base_pairs.parquet").rename(columns={"P": "Pb", "R": "Rb", "F": "Fb", "plen": "Nb"})
d = P.assign(P2=P2, F2=F2, sp=sp).merge(A[["id", "ya", "gi", "Pa", "Ra", "Fa", "Na"]], on=["id", "ya", "gi"], how="left").merge(B[["id", "ya", "gi", "Pb", "Nb"]], on=["id", "ya", "gi"], how="left")
print("pairs", len(d), "matched in actual stroke build", d.Pa.notna().sum(), "| base check: |P - Pb| max", (d.P - d.Pb).abs().max(), "N vs Nb equal", (d.N == d.Nb).mean())
d = d[d.Pa.notna()]
d["act_extra"] = d.Na - d.N
print("stroke points per pair: simulated mean %.0f | actual mean %.0f | ratio of sums %.3f" % (d.sp.mean(), d.act_extra.mean(), d.sp.sum() / d.act_extra.sum()))
d["act_hit"] = (d.Pa * d.Na - d.P * d.N) / d.act_extra.replace(0, np.nan)
d["sim_hit"] = (d.P2 * (d.N + d.sp) - d.P * d.N) / d.sp.replace(0, np.nan)
d["pb"] = pd.cut(d.P, [-1, 0.5, 0.7, 0.9, 0.98, 0.999, 2], labels=["<.5", ".5-.7", ".7-.9", ".9-.98", ".98-.999", ">=.999"])
print(d.groupby("pb", observed=True).agg(n=("P", "size"), P=("P", "mean"), P_sim=("P2", "mean"), P_act=("Pa", "mean"), sim_hit=("sim_hit", "mean"), act_hit=("act_hit", "mean"),
                                         sp=("sp", "mean"), act_extra=("act_extra", "mean"), N=("N", "mean")).round(4).to_string())
