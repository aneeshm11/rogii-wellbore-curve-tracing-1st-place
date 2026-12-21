"""L8: member spread (std of p0..p4) at the same fused score, b12 (OOF second stages) vs test (final fits). Light job."""
import numpy as np, pandas as pd
pd.set_option("display.width", 220)
S = "/workspace/scratch/diag/shared"
C = ["id", "f", "p0", "p1", "p2", "p3", "p4", "mode_id"]
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=C); t = pd.read_parquet(f"{S}/best_test_table.parquet", columns=C + ["f_raw"]); t["f"] = t.f_raw
rows = []
for nm, d in (("b12", v), ("test", t)):
    P = d[["p0", "p1", "p2", "p3", "p4"]].values; d = d.assign(pstd=P.std(1), d01=np.abs(P[:, 0] - P[:, 1]), fb=pd.cut(d.f, [0, 0.05, 0.2, 0.35, 0.5, 0.8, 0.95, 1.0], include_lowest=True))
    g = d.groupby(["mode_id", "fb"], observed=True).agg(n=("pstd", "size"), pstd=("pstd", "mean"), d01=("d01", "mean"))
    g.columns = [f"{nm}_{c}" for c in g.columns]; rows.append(g)
r = rows[0].join(rows[1]); r["ratio_test_b12"] = r.test_pstd / r.b12_pstd
print("member spread (std of p0..p4) at the same fused score, by mode (0 rgb, 1 rgba, 2 pal, 3 bw):"); print(r.round(4).to_string())
w = r.test_n / r.test_n.sum(); print(f"test-weighted mean spread: b12 {np.sum(w * r.b12_pstd):.4f} vs test {np.sum(w * r.test_pstd):.4f}")
