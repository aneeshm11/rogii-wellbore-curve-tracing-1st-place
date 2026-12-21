"""Every vertical gap inside a KEPT candidate of the d10 pipeline on held-out wells: is the annotation one object across
the gap (a null) or two objects (a section seam)?  Plus image features of the gap rows (blank band, full-width dark
line), how many kept candidates of the window share the gap, and the sideways offset across it."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, infer, store
PRED = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rogii/work/runs/merged/s13s_d10/val"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/workspace/scratch/geo/seam_events.parquet"
LABEL = int(os.environ.get("LABEL", 1)); TAU = 0.35; MING = 4          # gap >= 4 mask rows (8 px)
PMIN = float(os.environ.get("PMIN", 0.3))        # candidates with a raw class score >= PMIN
IDS = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)

def one(wid):
    out = []
    try:
        st = store.open_store(wid); ann = data.Ann(wid) if LABEL else None
        for w in infer.load_dump(f"{PRED}/{wid}.npz"):
            ya = int(w["ya"]); ks = np.flatnonzero(w["prob"] >= PMIN)
            if len(ks) == 0: continue
            lo = w["lo"][ks].astype(np.float32); hi = w["hi"][ks].astype(np.float32); pres = lo >= 0; R = lo.shape[1]
            cx = 2.0 * (lo + hi) / 2 + 1.0                                         # px
            ev = []
            for q in range(len(ks)):
                rr = np.flatnonzero(pres[q])
                if len(rr) < 20: continue
                brk = np.flatnonzero(np.diff(rr) > MING)
                for b in brk:
                    ev.append((q, int(rr[b]), int(rr[b + 1])))
            if not ev: continue
            img = None; gt = None
            for (q, ra, rb) in ev:
                if img is None:
                    img = st.crop(int(ya), min(st.H, int(ya) + 1600), 0, st.W); mn = img.min(2); mx = img.max(2)
                    ink_row = (mn < 200).mean(1); dark_row = (mx < 100).mean(1)
                    if LABEL:
                        lohi, z, ids = ann.crop(int(ya), int(ya) + 1600, 0, st.W, min_rows=4)
                        glo = lohi[:, :, 0].astype(np.float32); ghi = lohi[:, :, 1].astype(np.float32); gp = ghi >= glo; gc = (glo + ghi) / 2
                ya_, yb_ = 2 * ra + 1, 2 * rb                                        # image rows of the gap (exclusive of the masks)
                H = img.shape[0]; a_ = min(H - 1, ya_); b_ = min(H, max(a_ + 1, yb_))
                # segments above / below (up to 150 mask rows)
                rr = np.flatnonzero(pres[q]); up = rr[(rr <= ra) & (rr > ra - 150)]; dn = rr[(rr >= rb) & (rr < rb + 150)]
                x_up = float(cx[q, up[-5:]].mean()); x_dn = float(cx[q, dn[:5]].mean())
                # how many kept candidates of the window share the gap
                span = pres[:, max(0, ra - 20):ra + 1].any(1) & pres[:, rb:min(R, rb + 21)].any(1)
                hole = ~pres[:, ra + 1:rb].any(1)
                d = dict(id=wid, ya=int(ya), k=int(ks[q]), prob=float(w["prob"][ks[q]]), ra=ra, rb=rb, gap=int(yb_ - ya_), dx=abs(x_dn - x_up), x=x_up, n_kept=len(ks), n_span=int(span.sum()), n_share=int((span & hole).sum()),
                         up=len(up), dn=len(dn), ink_min=float(ink_row[a_:b_].min()), ink_mean=float(ink_row[a_:b_].mean()), blank=int((ink_row[a_:b_] < 0.03).sum()),
                         dark_max=float(dark_row[a_:b_].max()), dark_rows=int((dark_row[a_:b_] > 0.5).sum()),
                         dark_max_ctx=float(dark_row[max(0, a_ - 12):min(H, b_ + 12)].max()))
                if LABEL:
                    def match(rows):
                        rows2 = np.clip(2 * rows + 1, 0, gp.shape[1] - 1); x = cx[q, rows]
                        if len(gc) == 0: return -1, 0.0, 0
                        hit = gp[:, rows2] & (np.abs(gc[:, rows2] - x[None]) <= 5)
                        sh = hit.mean(1); j = int(sh.argmax()); return (int(ids[j]) if sh[j] >= 0.5 else -1), float(sh[j]), j
                    ju, su, iu = match(up); jd, sd, idn = match(dn)
                    # a seam proper: the object above ENDS at the gap and the object below STARTS at it
                    ru = np.flatnonzero(gp[iu]) if len(gc) else np.zeros(0, int); rd = np.flatnonzero(gp[idn]) if len(gc) else np.zeros(0, int)
                    if len(gc) == 0:
                        d.update(g_up=-1, g_dn=-1, s_up=0.0, s_dn=0.0, up_ends=False, dn_starts=False, same_gap=False, label=-1, swap=0); out.append(d); continue
                    up_ends = bool(len(ru) and ru[-1] <= yb_ + 6); dn_starts = bool(len(rd) and rd[0] >= ya_ - 6)
                    # does the object above have its own gap here (a null inside one object)?
                    same_gap = bool(ju >= 0 and ju == jd and not gp[iu][min(a_ + 2, gp.shape[1] - 1):max(a_ + 3, b_ - 2)].any())
                    d.update(g_up=ju, g_dn=jd, s_up=su, s_dn=sd, up_ends=up_ends, dn_starts=dn_starts, same_gap=same_gap,
                             label=(-1 if (ju < 0 or jd < 0) else 1 if (ju != jd and up_ends and dn_starts) else 0), swap=int(ju >= 0 and jd >= 0 and ju != jd and not (up_ends and dn_starts)))
                out.append(d)
        st.close()
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:200]))
    return out

if __name__ == "__main__":
    t0 = time.time(); ids = IDS
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet(OUT)
    if "err" in d.columns and d.err.notna().any(): print("errors:", int(d.err.notna().sum()), d.err.dropna().head(3).tolist()); d = d[d.ya >= 0]
    print(f"{d.id.nunique()} wells, {len(d)} gap events inside kept candidates | {time.time() - t0:.0f}s")
    if LABEL:
        print("label: no seam", int((d.label == 0).sum()), "(of them: one object with its own gap", int(d.same_gap.sum()), ", strand ambiguity", int(d.swap.sum()), ") | seam (object above ends, object below starts)", int((d.label == 1).sum()), "in", d[d.label == 1].id.nunique(), "wells | unmatched side", int((d.label < 0).sum()))
