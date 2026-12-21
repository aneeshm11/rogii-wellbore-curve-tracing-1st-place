"""Training tables of the bundle specialists r51_rib and r53_ribc, derived from the annotations (therefore not part of our dataset).

  python reproduce/make_bundle_tables.py <work folder with ann/ and store/> <output folder, e.g. rogii_artifacts/bundle> [processes]

  ribbon_table.parquet       bundle regions in up to 12 random windows per well            (r51_rib)
  ribbon_table_all.parquet   bundle regions in all windows                                 (r53_ribc)
  strand_colors_all.parquet  most frequent ink colours along every annotated curve there   (r53_ribc)
A bundle = at least three annotated curves whose median distance over 100 or more common rows is at most 24 px; region = extent +- 24 px.
"""
import os, sys
from multiprocessing import get_context
from pathlib import Path

WORK, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); NP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
CODE = Path(os.environ.get("RG_CODE", Path(__file__).resolve().parent.parent / "solution" / "code"))
os.environ.setdefault("RG_WORK", WORK); os.environ.setdefault("RG_CODE", str(CODE)); os.environ.setdefault("RG_TMP", OUT); os.environ.setdefault("RG_DATA", WORK); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(CODE))
import numpy as np, pandas as pd
from lib import data, mt, store

ZOOM = 3


def regions(a):
    wid, nwin = a; out = []; ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid); Wd = st.W; st.close()
    wins = [int(ya) for ya, _ in mt.windows(zone)]; rng = np.random.default_rng(7); done = 0
    for wi in rng.permutation(len(wins)):
        ya = wins[wi]; lohi, _, _ = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4); K = len(lohi)
        if K < 4: continue
        lo, hi = lohi[:, :, 0], lohi[:, :, 1]; pres = hi >= lo; c = (lo + hi) / 2; lab = np.arange(K)
        for i in range(K):
            for j in range(i + 1, K):
                both = pres[i] & pres[j]
                if both.sum() >= 100 and np.median(np.abs(c[i, both] - c[j, both])) <= 24: x, y = lab[i], lab[j]; lab[lab == y] = x
        for g in np.unique(lab):
            mem = np.flatnonzero(lab == g)
            if len(mem) < 3: continue
            x0 = int(np.floor(float(np.where(pres[mem], lo[mem], 1e9).min()) - 24)); x1 = int(np.ceil(float(np.where(pres[mem], hi[mem], -1e9).max()) + 24))
            if 40 <= x1 - x0 <= 352: out.append(dict(id=wid, ya=ya, x0=x0, x1=x1, strands=len(mem), W=ZOOM * (x1 - x0)))
        done += 1
        if done >= nwin: break
    return out


def colours(a):
    wid, yas = a; out = []; ann = data.Ann(wid)
    with store.open_store(wid) as st:
        Wd = st.W
        for ya in yas:
            img = st.crop(ya, ya + 1600, 0, Wd).astype(np.int32); code = img[..., 0] * 65536 + img[..., 1] * 256 + img[..., 2]; ink = img.min(-1) < 235; lohi, _, ids = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4)
            for j, k in enumerate(ids):
                lo, hi = lohi[j, :, 0], lohi[j, :, 1]; rr = np.flatnonzero(hi >= lo)
                if len(rr) == 0: continue
                c = np.clip(np.rint((lo[rr] + hi[rr]) / 2).astype(int), 1, Wd - 2); v = np.stack([code[rr, c + d] for d in (-1, 0, 1)], 1)[np.stack([ink[rr, c + d] for d in (-1, 0, 1)], 1)]; r = dict(id=wid, ya=ya, k=int(k), code=-1, share=0.0, code2=-1, share2=0.0, n_ink=int(len(v)), n_rows=int(len(rr)))
                if len(v) >= 20:
                    u, n = np.unique(v, return_counts=True); o = np.argsort(-n); r.update(code=int(u[o[0]]), share=float(n[o[0]] / n.sum()))
                    if len(u) > 1: r.update(code2=int(u[o[1]]), share2=float(n[o[1]] / n.sum()))
                out.append(r)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); w = data.wells_table()
    with get_context("fork").Pool(NP) as pool:
        for name, nwin in (("ribbon_table", 12), ("ribbon_table_all", 10 ** 6)):
            d = pd.DataFrame([r for rr in pool.map(regions, [(i, nwin) for i in w.id], chunksize=4) for r in rr]).merge(w[["id", "part", "mode"]], on="id", how="left"); d.to_parquet(f"{OUT}/{name}.parquet"); print(name, len(d), "regions in", d.id.nunique(), "wells", flush=True)
        J = [(i, sorted(int(y) for y in g.ya.unique())) for i, g in d.groupby("id")]; c = pd.DataFrame([r for rr in pool.map(colours, J, chunksize=2) for r in rr]); c.to_parquet(f"{OUT}/strand_colors_all.parquet"); print("strand_colors_all", len(c), "curves", flush=True)
