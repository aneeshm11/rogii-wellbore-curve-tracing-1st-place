"""CPU: confident predictions on (test) wells -> pseudo-annotations in the training format (self-training).

  bash cpu.sh 8 tools/make_pseudo.py <pred_dir> <out_dir> '{"col":"s2","hi":0.6,"lo":0.2}'

Per window a candidate is positive (score >= hi), negative (score <= lo) or uncertain. Only windows without uncertain
candidates enter the pseudo zone, so nothing doubtful is ever used as a target or as a negative. Inside such a window
the zone is, as in the real annotation, the x-range of the kept curves padded by 25 px. Kept candidates are linked
across windows into well-long curves (a curve cut at every window border would teach the model to stop there).
Outputs: <out_dir>/npz/<id>.npz (same layout as work/ann/npz) and <out_dir>/wells.parquet.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, data, geom
import stage2

PRED, OUT = sys.argv[1], sys.argv[2]
KW = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
COL, HI, LO = KW.get("col", "s2"), KW.get("hi", 0.6), KW.get("lo", 0.2)
CARVE = bool(KW.get("carve", False))     # keep the clean TRACKS of a window that has uncertain candidates elsewhere (hard wells keep more windows)
TABLE = None


def one(wid):
    try:
        ws = infer.load_dump(f"{PRED}/{wid}.npz")
        g = TABLE.get(wid)
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()} if g is not None else {}
        clean = []; ws2 = []; uncx = []; nz_win = 0
        for w in ws:
            p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
            unc = (p > LO) & (p < HI)
            w2 = dict(w); w2["prob"] = np.where(p >= HI, p, 0.0).astype(np.float32)
            ws2.append(w2); clean.append(not bool(unc.any()))
            ux = []
            for k in np.flatnonzero(unc):                      # x-range (px) of every uncertain candidate
                pr = w["lo"][k] >= 0
                if pr.any(): ux.append((2.0 * float(w["lo"][k][pr].min()), 2.0 * float(w["hi"][k][pr].max()) + 1.0))
            uncx.append(ux)
        ids, nch = infer.link_chains_overlap(ws2, tau_link=HI)
        curves = {}; zone = []
        for w, cid, ok_win, ux in zip(ws2, ids, clean, uncx):
            if not ok_win and not CARVE:
                continue
            nz0 = len(zone)
            xr = []
            for k in np.flatnonzero(w["prob"] >= HI):
                parts = stage2.decode(w, int(k))
                if not parts or infer.piece_len(parts) < 50:
                    continue
                c = int(cid[k])
                curves.setdefault(c, []).extend(parts)
                pts = np.concatenate(parts)
                xr.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
            # zone rectangles of this window: x-clusters of the kept curves (one per track), padded like the real ones
            xr.sort()
            cur = None
            def emit(c_):                                      # a track is a zone rectangle unless an uncertain candidate reaches into it
                if any(not (ub < c_[0] - 25 or ua > c_[1] + 25) for ua, ub in ux):
                    return
                zone.append([c_[0] - 25, w["ya"], c_[1] + 25, w["yb"]])
            for a, b in xr:
                if cur is None or a > cur[1] + 30:
                    if cur is not None: emit(cur)
                    cur = [a, b]
                else:
                    cur[1] = max(cur[1], b)
            if cur is not None: emit(cur)
            nz_win += int(len(zone) > nz0)
        if not curves or not zone:
            return wid, 0, 0, 0, sum(clean), len(ws)
        pts_all, part_len, part_curve = [], [], []
        for j, (c, parts) in enumerate(sorted(curves.items())):
            for a in sorted(parts, key=lambda q: q[0, 1]):
                pts_all.append(np.rint(a).astype(np.int32)); part_len.append(len(a)); part_curve.append(j)
        os.makedirs(f"{OUT}/npz", exist_ok=True)
        np.savez(f"{OUT}/npz/{wid}.npz", pts=np.concatenate(pts_all), part_len=np.asarray(part_len, np.int32), part_curve=np.asarray(part_curve, np.int32),
                 zone=np.asarray(zone, np.float32), n_curves=np.int32(len(curves)))
        return wid, len(curves), len(zone), int(sum(part_len)), (nz_win if CARVE else sum(clean)), len(ws), json.dumps(np.round(np.asarray(zone), 1).tolist())
    except Exception as e:
        import traceback
        return wid, -1, 0, 0, 0, 0, traceback.format_exc()[-300:]


if __name__ == "__main__":
    t0 = time.time()
    t = pd.read_parquet(f"{PRED}/{KW.get('table', 'cands_s2.parquet')}") if COL != "prob" else pd.read_parquet(f"{PRED}/cands.parquet")
    TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    meta = pd.concat([data.test_table(), data.wells_table()[["id", "H", "W", "mode", "C", "dtype", "photo"]]]).drop_duplicates("id").set_index("id")
    rows = []
    for r in res:
        if r[1] > 0:
            rows.append(dict(id=r[0], part="pseudo", n_curves=r[1], n_zone=r[2], zone=r[6], H=int(meta.loc[r[0], "H"]), W=int(meta.loc[r[0], "W"]),
                             mode=meta.loc[r[0], "mode"], clean_frac=r[4] / max(1, r[5])))
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True); d.to_parquet(f"{OUT}/wells.parquet")
    bad = [r for r in res if r[1] < 0]
    print(f"{len(ids)} wells -> {len(d)} with pseudo-annotation | errors {len(bad)} | clean windows {sum(r[4] for r in res)}/{sum(r[5] for r in res)}"
          f" | curves/well {d.n_curves.mean():.1f} | by mode {d['mode'].value_counts().to_dict()} | {time.time() - t0:.0f}s")
    if bad: print(bad[0][6])
