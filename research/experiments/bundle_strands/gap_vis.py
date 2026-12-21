"""Are the gaps inside annotated ribbon strands the rows where the strand's own colour is NOT visible?
For held-out ribbon strands with a pure colour (taken on rows where the strand is alone): every row of the strand's
depth span is either annotated or inside a gap (null); 'visible' = a pixel of the strand's colour within +-3 px of the
annotated (or, in a gap, linearly interpolated) position."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store

def one(wid):
    out = []
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid)
        wins = [int(ya) for ya, zc in mt.windows(zone)]; rng = np.random.default_rng(1); done = 0
        for wi in rng.permutation(len(wins)):
            ya = wins[wi]
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, st.W, min_rows=4)
            K = len(lohi)
            if K < 6: continue
            img = st.crop(ya, min(st.H, ya + 1600), 0, st.W).astype(np.float32) / 255.0; H, Wd = img.shape[:2]
            lo = lohi[:, :H, 0].astype(np.float32); hi = lohi[:, :H, 1].astype(np.float32); pres = hi >= lo; c = (lo + hi) / 2
            cm = np.where(pres, c, np.nan)
            for i in range(K):
                rr = np.flatnonzero(pres[i])
                if len(rr) < 200: continue
                oth = np.delete(cm, i, 0); dmin = np.nanmin(np.abs(oth - cm[i][None]), 0) if len(oth) else np.full(H, np.inf)
                dmin = np.where(np.isfinite(dmin), dmin, np.inf)
                near = int((pres[i] & (dmin <= 24)).sum())
                if near < 0.5 * len(rr): continue                                  # a ribbon strand: another strand within 24 px for most rows
                iso = np.flatnonzero(pres[i] & (dmin > 6))
                if len(iso) < 30: continue
                xi = np.clip(np.rint(c[i, iso]).astype(int), 1, Wd - 2)
                patch = np.stack([img[iso, xi + dx] for dx in (-1, 0, 1)], 1); strength = (1 - patch).max(2); j = strength.argmax(1)
                px = patch[np.arange(len(iso)), j]; ok = strength[np.arange(len(iso)), j] >= 0.3
                if ok.sum() < 20: continue
                col = np.median(px[ok], 0)
                if np.abs(px[ok] - col).max(1).mean() > 0.12: continue             # no stable pure colour
                r0, r1 = rr[0], rr[-1]; span = np.arange(r0, r1 + 1)
                xin = np.interp(span, rr, c[i, rr])                                 # annotated or interpolated position
                xs = np.clip(np.rint(xin).astype(int), 3, Wd - 4)
                vis = np.zeros(len(span), bool)
                for dx in range(-3, 4):
                    vis |= np.abs(img[span, xs + dx] - col[None]).max(1) <= 0.12
                gp = pres[i, span]
                out.append(dict(id=wid, ya=ya, K=K, rows=len(span), ann_rows=int(gp.sum()), gap_rows=int((~gp).sum()), vis_ann=float(vis[gp].mean()), vis_gap=float(vis[~gp].mean()) if (~gp).any() else np.nan,
                                ngaps=int((np.diff(gp.astype(int)) == -1).sum()), sat=float(col.max() - col.min()), dark=float(1 - col.max()),
                                hidden_but_ann=int((gp & ~vis).sum()), visible_but_gap=int((~gp & vis).sum())))
            done += 1
            if done >= 6: break
        st.close()
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:160]))
    return out

if __name__ == "__main__":
    w = data.wells_table(); ids = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))].id.tolist(); t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("/workspace/scratch/bundle/gap_vis.parquet")
    if "err" in d.columns and d.err.notna().any(): print("errors", int(d.err.notna().sum()), d.err.dropna().head(2).tolist()); d = d[d.ya >= 0]
    print(f"{d.id.nunique()} wells, {len(d)} ribbon strands with a pure colour | {time.time() - t0:.0f}s")
    A = d.ann_rows.sum(); G = d.gap_rows.sum()
    print(f"rows annotated {int(A)} | rows inside gaps {int(G)} ({G / (A + G):.3f} of the span rows) | strands with at least one gap: {(d.ngaps > 0).mean():.2f}")
    print(f"own colour visible on annotated rows: {np.average(d.vis_ann, weights=d.ann_rows):.3f} | on gap rows: {np.average(d.vis_gap.fillna(0), weights=d.gap_rows):.3f}")
    print(f"annotated although the colour is hidden: {int(d.hidden_but_ann.sum())} rows ({d.hidden_but_ann.sum() / A:.3f} of annotated) | gap although the colour is visible: {int(d.visible_but_gap.sum())} rows ({d.visible_but_gap.sum() / max(1, G):.3f} of gap rows)")
    g = d[d.gap_rows > 0]; print(f"strands with gaps: {len(g)} | their gap share {g.gap_rows.sum() / (g.gap_rows.sum() + g.ann_rows.sum()):.3f} | visible on gap rows: quartiles {np.quantile(g.vis_gap.dropna(), [.25, .5, .75]).round(2).tolist()}")
