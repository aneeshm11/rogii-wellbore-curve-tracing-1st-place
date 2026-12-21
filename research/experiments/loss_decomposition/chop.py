"""How common is the 'chopped' annotation style: one visual curve annotated as consecutive separate objects (object B starts
where object A ends, at nearly the same x)?  All training wells; per well: number of continuation joints, their spacing."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, imio
W = data.wells_table().set_index("id")

def one(wid):
    try: curves, zone = imio.load_ann(wid)
    except Exception: return None
    ends = []
    for ci, parts in enumerate(curves):
        pp = [np.asarray(p, float) for p in parts if len(p) >= 2]
        if not pp: continue
        a = pp[0][0]; b = pp[-1][-1]
        ends.append((ci, a[0], a[1], b[0], b[1]))
    if not ends: return None
    E = np.array(ends); n = len(E); joints = []
    for i in range(n):
        # object j that starts within 40 rows after (or 15 rows before) the end of object i, within 25 px in x
        dy = E[:, 2] - E[i, 4]; dx = np.abs(E[:, 1] - E[i, 3])
        m = (dy >= -15) & (dy <= 40) & (dx <= 25); m[i] = False
        if m.any():
            j = int(np.flatnonzero(m)[np.argmin(np.abs(dy[m]) + dx[m])]); joints.append((float(E[i, 4]), float(dy[j]), float(E[j, 1] - E[i, 3])))
    ys = np.sort(np.array([j[0] for j in joints])) if joints else np.zeros(0)
    sp = np.diff(np.unique(np.round(ys / 8) * 8)) if len(ys) > 1 else np.zeros(0)
    sp = sp[sp > 100]
    zy = np.array([[z[1], z[3]] for z in zone]); 
    return dict(id=wid, n_obj=n, n_joint=len(joints), n_joint_rows=int(len(np.unique(np.round(ys / 16)))) if len(ys) else 0,
                sp_med=float(np.median(sp)) if len(sp) else np.nan, sp_cv=float(sp.std() / sp.mean()) if len(sp) > 2 else np.nan,
                gap_med=float(np.median([j[1] for j in joints])) if joints else np.nan, n_zone=len(zone), zone_h_med=float(np.median(zy[:, 1] - zy[:, 0])))

if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = [r for r in pool.map(one, list(W.index), chunksize=16) if r]
    d = pd.DataFrame(res).set_index("id"); d["mode"] = W.loc[d.index, "mode"]; d["W"] = W.loc[d.index, "W"]; d["H"] = W.loc[d.index, "H"]; d["part"] = W.loc[d.index, "part"]
    d.to_parquet("/workspace/scratch/lift/chop.parquet")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(f"{len(d)} wells | {time.time() - t0:.0f}s")
    for k in (1, 3, 5, 10):
        m = d.n_joint_rows >= k; print(f"wells with >= {k} continuation joints (distinct rows): {int(m.sum())} ({m.mean():.1%}) | by mode: {d[m].groupby('mode').size().to_dict()} | share within mode: {(d[m].groupby('mode').size() / d.groupby('mode').size()).round(3).to_dict()}")
    c = d[d.n_joint_rows >= 3]
    print("\nwells with >= 3 joints: by (mode, W), top groups:"); g = c.groupby(["mode", "W"]).size().rename("chopped").to_frame(); g["all"] = d.groupby(["mode", "W"]).size().reindex(g.index); g["share"] = g.chopped / g["all"]
    print(g.sort_values("chopped", ascending=False).head(25).round(2).to_string())
    print("\nregular spacing (cv < 0.15) among wells with >= 5 joints:", int(((d.n_joint_rows >= 5) & (d.sp_cv < 0.15)).sum()), "| median spacing quantiles:", d[d.n_joint_rows >= 5].sp_med.quantile([0.1, 0.5, 0.9]).round(0).tolist())
    print("b12 wells with >= 3 joints:", d[(d.part == "b12") & (d.n_joint_rows >= 3)][["mode", "W", "H", "n_obj", "n_joint_rows", "sp_med", "sp_cv", "gap_med"]].round(2).to_string())
