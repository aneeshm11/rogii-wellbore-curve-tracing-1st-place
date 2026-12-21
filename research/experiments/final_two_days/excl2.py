import pandas as pd, re
f = pd.read_parquet("/workspace/scratch/fx/inodes.parquet"); W = "/workspace/rogii/"; S = "/workspace/scratch/"; a92 = set(f[f.path.str.startswith(W + "repro/artifacts_s92/")].ino)
def show(title, pre, depth, lim=0.05, top=60):
    g = f[f.path.str.startswith(pre)].copy(); g["k"] = g.path.str[len(pre):].str.split("/").str[:depth].str.join("/"); g["inpkg"] = g.ino.isin(a92); g["x"] = g["size"].where(~g.inpkg, 0); r = g.groupby("k").agg(GB=("size", lambda s: s.sum() / 1e9), not_in_package=("x", lambda s: s.sum() / 1e9), files=("size", "size")).sort_values("not_in_package", ascending=False); print("=====", title); print(r[r.not_in_package > lim].head(top).round(2).to_string())
show("runs / predictions", W + "work/runs/", 2, .12, 45)
show("fx", S + "fx/", 1, .04, 60); show("fs", S + "fs/", 1, .02); show("subs", W + "subs/", 1, .05)
g = f[f.path.str.startswith(S) & ~f.path.str.startswith((S + "fx/", S + "fs/", S + "repro_run/"))].copy(); g["k"] = g.path.str[len(S):].str.split("/").str[:2].str.join("/"); r = g.groupby("k")["size"].agg(["sum", "size"]).sort_values("sum", ascending=False); r["sum"] /= 1e9; print("===== scratch rest"); print(r.head(22).round(2).to_string())
g = f[f.path.str.startswith(S + "fx/")]; e = g.path.str.extract(r"\.([a-z0-9]+)$")[0]; print("===== fx by type"); r = g.groupby(e)["size"].agg(["sum", "size"]).sort_values("sum", ascending=False); r["sum"] /= 1e9; print(r.head(10).round(3).to_string())
