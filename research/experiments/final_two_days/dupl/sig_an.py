import pandas as pd, numpy as np
L = "/workspace/scratch/fx/dupl"; s = pd.concat([pd.read_parquet(f"{L}/sig_{i}.parquet") for i in range(3)], ignore_index=True); print("failed", int((s.c < 0).sum())); s = s[s.c >= 0]; S = pd.read_parquet(f"{L}/sector_wells2.parquet")
N = ["black", "red", "green", "blue", "yellow", "cyan", "magenta"]; s = s[s.alone >= 40].copy(); s["col"] = s[N].idxmax(axis=1); s["top"] = s[N].max(axis=1); s["gap"] = s.white + s.grey; s["dash"] = (s.gap > .15) & (s.top < .86); s["sg"] = s.col + np.where(s.dash, " dashed", " solid")
w = s.groupby("id").agg(green_gap=("gap", lambda v: np.nan), n=("c", "size"))
g = s[s.col == "green"].groupby("id").apply(lambda d: np.average(d.gap, weights=d.alone), include_groups=False); b = s[s.col == "black"].groupby("id").gap.max(); ext = s[s.col.isin(["yellow", "cyan", "magenta"])].groupby("id").size()
S["green_gap"] = g; S["black_gap"] = b; S["ext"] = ext; S["ext"] = S.ext.fillna(0); S["nsig"] = s.groupby("id").sg.nunique()
def st(r):
    if r.ext >= 2: return "C colours"
    if np.isnan(r.green_gap): return "? no green"
    return "A green dashed" if r.green_gap > .15 else "B green solid"
S["style"] = S.apply(st, axis=1); print(pd.crosstab(S["style"], S.kk).to_string()); print(pd.crosstab(S["style"], [S.kk.isin([7, 8]) * S.kk, S.exact]).to_string())
print("green gap histogram", np.histogram(S.green_gap.dropna(), bins=[0, .02, .05, .08, .1, .12, .15, .18, .2, .25, .3, .4, 1])[0].tolist()); S.to_parquet(f"{L}/sector_wells3.parquet")
x = s.merge(S[["style", "kk"]], left_on="id", right_index=True); print(x.groupby(["style", "sg"]).size().unstack(0).fillna(0).astype(int).to_string())
print(S[S.part == "b12"].sort_values(["style", "kk"])[["kk", "exact", "best", "green_gap", "black_gap", "ext", "nsig", "style", "mode"]].round(2).to_string())
