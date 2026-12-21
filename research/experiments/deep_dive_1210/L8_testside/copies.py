"""L8: "duplicated layout" scans (the same log printed twice side by side): candidate pairs in one window with the same
shape statistics (x_std, jitter, length, row span) and a large x offset.  Per well share of candidates with such a copy
partner; on b12: which copy the annotator traced (left / right / both / none) and what those wells score.  Light job."""
import numpy as np, pandas as pd
OUT = "/workspace/scratch/diag/L8_testside"; S = "/workspace/scratch/diag/shared"
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 80)
C = ["id", "ya", "k", "f", "x_mean", "x_std", "jitter", "length", "row0", "row1", "rows_frac", "zfrac", "Wimg"]
def pairs(d):
    out = []
    for (wid, ya), g in d[(d.rows_frac > 0.3) & (d.x_std > 3)].groupby(["id", "ya"]):
        if len(g) < 2: continue
        a = g[["x_mean", "x_std", "jitter", "length", "row0", "row1"]].values; ks = g.k.values
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if abs(a[i, 0] - a[j, 0]) < 0.15: continue
                if abs(a[i, 1] - a[j, 1]) > 0.04 * max(a[i, 1], a[j, 1]) + 1: continue
                if abs(a[i, 2] - a[j, 2]) > 0.06 * max(a[i, 2], a[j, 2]) + 0.1: continue
                if abs(a[i, 3] - a[j, 3]) > 0.04 * max(a[i, 3], a[j, 3]): continue
                if abs(a[i, 4] - a[j, 4]) > 0.03 or abs(a[i, 5] - a[j, 5]) > 0.03: continue
                l, r = (i, j) if a[i, 0] < a[j, 0] else (j, i)
                out.append((wid, ya, ks[l], ks[r]))
    return pd.DataFrame(out, columns=["id", "ya", "kl", "kr"])
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=C + ["paired", "counted"]); t = pd.read_parquet(f"{S}/best_test_table.parquet", columns=C + ["f_raw"])
for nm, d in (("b12", v), ("test", t)):
    p = pairs(d); d2 = d.set_index(["id", "ya", "k"])
    n_c = d[(d.rows_frac > 0.3) & (d.x_std > 3)].groupby("id").size()
    share = (p.groupby("id").size() * 2 / n_c).reindex(n_c.index).fillna(0).clip(upper=1)
    print(f"{nm}: copy pairs {len(p)} in {p.id.nunique()} wells; wells with copy share >= 0.3: {(share >= 0.3).sum()}, >= 0.5: {(share >= 0.5).sum()}")
    share.rename("copy_share").to_frame().to_parquet(f"{OUT}/copy_share_{nm}.parquet")
    if nm == "b12":
        sc = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
        pl = d2.loc[list(zip(p.id, p.ya, p.kl))]; pr = d2.loc[list(zip(p.id, p.ya, p.kr))]
        p["pl"] = pl.paired.values; p["pr"] = pr.paired.values; p["fl"] = pl.f.values; p["fr"] = pr.f.values
        p["cl"] = pl.counted.values; p["cr"] = pr.counted.values
        g = p.groupby("id").agg(n=("kl", "size"), left_paired=("pl", "mean"), right_paired=("pr", "mean"), left_counted=("cl", "mean"), right_counted=("cr", "mean"),
                                left_kept=("fl", lambda x: (x >= 0.35).mean()), right_kept=("fr", lambda x: (x >= 0.35).mean()))
        g["copy_share"] = share.reindex(g.index); g["s"] = sc.reindex(g.index)
        print(g[g.copy_share >= 0.3].sort_values("copy_share", ascending=False).round(2).to_string())
        print(f"b12 wells copy share >= 0.3: mean score {sc.reindex(share[share >= 0.3].index).mean():.3f} vs others {sc.reindex(share[share < 0.3].index).mean():.3f}")
    else:
        st = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
        x = st.join(share.rename("copy_share"))
        print(x[x.copy_share >= 0.3].sort_values("copy_share", ascending=False)[["mode", "W", "fam", "copy_share", "pred", "kin_pw", "empty_share", "clean_share"]].round(2).head(40).to_string())
        print(f"test wells copy share >= 0.3: {int((x.copy_share >= 0.3).sum())}, predicted mean {x[x.copy_share >= 0.3].pred.mean():.3f}, predicted loss {(1 - x[x.copy_share >= 0.3].pred).sum() / 10:.2f} pt")
