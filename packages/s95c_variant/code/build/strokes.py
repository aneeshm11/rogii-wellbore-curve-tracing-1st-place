import os, sys, json, time, csv, io, zipfile, hashlib, math, copy, importlib.util
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, os.environ["RG_CODE"])
sys.path.insert(0, os.path.join(os.environ["RG_CODE"], "tools"))
from lib import infer, geom, mt, data
import stage2

TAU = 0.35
DEC = dict(stage2.DEC)
assert DEC == dict(wide=3.0, max_gap=2, max_jump=64.0, simplify=0.75, sx=-0.5, sy=0.4), DEC
MAXV = 4_800_000
ZONE = np.array([[-1e6, -1e6, 1e6, 1e6]])

_spec = importlib.util.spec_from_file_location("official_metric_build", os.path.join(os.environ["RG_DATA"], "metric.py"))
M = importlib.util.module_from_spec(_spec)
sys.modules["official_metric_build"] = M
_spec.loader.exec_module(M)


def load_scores(path, col="f"):
    t = pd.read_parquet(path, columns=["id", "ya", "k", col])
    return {wid: {(int(a), int(b)): float(c) for a, b, c in zip(g.ya, g.k, g[col])} for wid, g in t.groupby("id")}


PRED = os.environ["BT_PRED"]
KM = load_scores(os.environ["BT_TABLE"], os.environ.get("BT_COL", "f"))
PRED_OF = {}
MODE_OF = {**dict(zip(data.wells_table().id, data.wells_table()["mode"])), **dict(zip(data.test_table().id, data.test_table()["mode"]))}
ALT = set()
if os.environ.get("BT_ALT_MODES"):
    _m = set(os.environ["BT_ALT_MODES"].split(","))
    ALT = {w for w, mo in MODE_OF.items() if mo in _m}
    _km2 = load_scores(os.environ["BT_ALT_TABLE"], os.environ.get("BT_ALT_COL", "f"))
    for w in ALT:
        if w in _km2:
            KM[w] = _km2[w]
            PRED_OF[w] = os.environ["BT_ALT_PRED"]
SPEC = None
csv.field_size_limit(1 << 31)


def wc_ident(w, tau=TAU, stride=2, wide=3.0, max_gap=2, min_len=50.0, min_rows=6, simplify=0.75, max_jump=64.0, sx=-0.5, sy=0.4):
    out = []
    sc = w["prob"]
    for k in np.flatnonzero(sc >= tau):
        lo = w["lo"][k].astype(np.float32)
        hi = w["hi"][k].astype(np.float32)
        ok = lo >= 0
        if ok.sum() < min_rows:
            continue
        pl = np.where(ok, stride * lo + (stride - 1) / 2 + 0.5, geom.INF).astype(np.float32)
        ph = np.where(ok, stride * hi + (stride - 1) / 2 + 0.5, -geom.INF).astype(np.float32)
        pp = geom.rows_to_polyline(pl, ph, y0=w["ya"] + (stride - 1) / 2, wide=wide, max_gap=max_gap, ystep=float(stride),
                                   max_jump=max_jump, frac=0.5, margin=1.0, band_rows=None, group=None, theta=0.5, mode="group",
                                   ex_min=4.0, cw=2, blob_trim=0, blob_min=4)
        pp = [geom.simplify(p, simplify) for p in pp]
        pp = [p for p in pp if len(p) >= 2]
        if sx or sy:
            pp = [p + np.array([sx, sy], p.dtype) for p in pp]
        if not pp or infer.piece_len(pp) < min_len:
            continue
        pp = geom.split_long(pp)
        out.append(dict(k=int(k), s=float(sc[k]), parts=pp))
    return out


def windows_of(wid, km):
    ws = infer.load_dump(f"{PRED_OF.get(wid, PRED)}/{wid}.npz")
    out = []
    for w in ws:
        p = np.array([km.get((w["ya"], k), 0.0) for k in range(len(w["prob"]))], np.float32)
        w2 = dict(w)
        w2["mult_raw"] = w["mult"]
        w2["prob"] = p
        out.append(w2)
    return out


def pack(per_window, max_curves=300):
    n = min(max_curves, max((len(v) for v in per_window), default=0))
    curves = [[] for _ in range(n)]
    for lst in per_window:
        order = sorted(range(len(lst)), key=lambda i: -lst[i]["s"])[:n]
        for j, i in enumerate(order):
            curves[j].extend(lst[i]["parts"])
    return [c for c in curves if c][:300]


def strokes(w, k, ya, spec, plen):
    lo = w["lo"][k].astype(np.float32)
    hi = w["hi"][k].astype(np.float32)
    rows = np.flatnonzero(lo >= 0)
    if len(rows) == 0:
        return []
    r0, r1 = rows[0], rows[-1]
    width = (hi[rows] - lo[rows]) * 2.0
    dend = np.minimum(rows - r0, r1 - rows)
    sel = np.ones(len(rows), bool)
    sel &= width > 3.0
    if spec.get("dend", 0):
        sel &= dend >= spec["dend"]
    if spec.get("xmargin"):
        cxr = lo[rows] + hi[rows] + 0.5
        xmn = 2.0 * lo[rows].min() + 0.5
        xmx = 2.0 * hi[rows].max() + 1.5
        sel &= (cxr - xmn >= spec["xmargin"]) & (xmx - cxr >= spec["xmargin"])
    rows = rows[sel]
    width = width[sel]
    if len(rows) < spec.get("min_rows", 10):
        return []
    K = float(spec.get("K", 1.0))
    if K <= 0:
        return []
    per_dot = max(50.0, min(float(spec.get("max_dot", 400.0)), K * plen / len(rows)))
    D = float(spec.get("dot_len", 50.0))
    if K * plen / len(rows) < D:
        n_dots = max(1, int(round(K * plen / D)))
        if spec.get("pick") == "widest":
            rows = np.sort(rows[np.argsort(-width, kind="stable")[:min(n_dots, len(rows))]])
        else:
            rows = rows[np.linspace(0, len(rows) - 1, min(n_dots, len(rows))).round().astype(int)]
        width = (hi[rows] - lo[rows]) * 2.0
        per_dot = D
    out = []
    cx = lo[rows] + hi[rows] + 1.0 + spec.get("sx", -0.5)
    cy = ya + 0.5 + 2.0 * rows + spec.get("sy", 0.4)
    for x, y, wd in zip(cx, cy, width):
        a = max(1.0, min(float(spec.get("a_max", 4.0)), wd / 4.0))
        t = int(math.ceil(per_dot / (2 * a)))
        xs = np.where(np.arange(t + 1) % 2 == 0, x - a, x + a)
        out.append(np.rint(np.column_stack([xs, np.full(t + 1, y)])).astype(np.int64))
    return out


def add_strokes(cands, w, spec):
    f = (float(spec.get("wref", 29.0)) / max(1, spec["_nwin"])) ** float(spec.get("wgam") or 0.0)
    f *= (float(spec.get("cref", 4.0)) / max(1, len(cands))) ** float(spec.get("wdel") or 0.0)
    f = min(float(spec.get("f_hi", 4.0)), max(float(spec.get("f_lo", 0.25)), f))
    spec = dict(spec)
    spec["K"] = float(spec["K"]) * f
    for c in cands:
        plen = infer.piece_len(c["parts"][:c["n_orig"]])
        c["parts"] = c["parts"] + strokes(w, c["k"], w["ya"], spec, plen)
    return cands


def build_one(wid, spec):
    ws = windows_of(wid, KM[wid])
    dec = dict(DEC)
    dec.update(spec.get("dec", {}))
    per = []
    for w in ws:
        cands = wc_ident(w, **dec)
        for c in cands:
            c["n_orig"] = len(c["parts"])
        if spec["kind"] == "strokes":
            cands = add_strokes(cands, w, dict(spec, _nwin=len(ws)))
        per.append(cands)
    curves = pack(per)
    nv = sum(len(a) for c in curves for a in c)
    if nv > MAXV:
        return wid, None, nv
    return wid, mt.curves_to_json(curves, ndigits=1), nv


def build(wid):
    spec = SPEC
    if not spec.get("auto_K"):
        return build_one(wid, spec)
    f = 1.0
    while True:
        s = copy.deepcopy(spec)
        s["K"] = float(s.get("K", 1.0)) * f
        r = build_one(wid, s)
        if r[1] is not None or f < 0.1:
            return r
        f *= 0.5


def job(wid):
    if wid not in KM:
        return wid, "[]", 0, 0, "no candidates (empty well)"
    _, js, nv = build(wid)
    if js is None:
        return wid, None, nv, 0, "over vertex budget"
    err = ""
    try:
        ncur = len(M._parse_curves(js, M.ParticipantVisibleError, f"well {wid}"))
    except Exception as e:
        ncur, err = -1, repr(e)[:200]
    if M._native_well("[]", js, ZONE, 1600) is None:
        err = (err + " | native kernel rejected").strip(" |")
    return wid, js, nv, ncur, err


def base_job(wid):
    _, js, _ = build(wid)
    return wid, js


if __name__ == "__main__":
    spec, out = json.loads(sys.argv[1]), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    ids = pd.read_csv(os.path.join(os.environ["RG_DATA"], "sample_submission.csv"), dtype={"id": str}).id.tolist()
    print(f"sample_submission ids {len(ids)} (unique {len(set(ids))}) | wells with candidates {len(KM)}", flush=True)
    samp = [w for w in ids if w not in ALT][::25]
    ref = {}
    with zipfile.ZipFile(os.environ["BT_REF"]) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline=""))
        next(r)
        for row in r:
            if row[0] in set(samp):
                ref[row[0]] = row[1]
    SPEC = {"kind": "base"}
    with get_context("fork").Pool(8) as pool:
        got = dict(pool.map(base_job, samp, chunksize=1))
    same = sum(got[w] == ref.get(w) for w in samp)
    print(f"base frame vs reference file: byte-identical {same}/{len(samp)} | {time.time() - t0:.0f}s", flush=True)
    if same != len(samp):
        sys.exit("base frame differs from the reference file: stop")
    SPEC = spec
    zpath = f"{out}/submission.csv.zip"
    nvs, ncs, errs, raw = [], [], [], 0
    md5 = hashlib.md5()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, z.open("submission.csv", "w", force_zip64=True) as fh:
        w = io.TextIOWrapper(fh, encoding="utf-8", newline="")
        cw = csv.writer(w, lineterminator="\n")
        cw.writerow(["id", "curves"])
        md5.update(b"id,curves\n")
        with get_context("fork").Pool(8) as pool:
            for wid, js, nv, nc, err in pool.imap(job, ids, chunksize=1):
                if js is None:
                    sys.exit(f"{wid}: {err}")
                if err:
                    errs.append((wid, err))
                buf = io.StringIO()
                csv.writer(buf, lineterminator="\n").writerow([wid, js])
                md5.update(buf.getvalue().encode())
                cw.writerow([wid, js])
                raw += len(js) + len(wid) + 4
                nvs.append(nv)
                ncs.append(nc)
        w.flush()
        w.detach()
    nvs, ncs = np.array(nvs), np.array(ncs)
    size = os.path.getsize(zpath)
    print(f"wells {len(nvs)} | errors {len(errs)} {errs[:3]} | curves max {ncs.max()} | vertices/well mean {nvs.mean():.0f} max {nvs.max()} "
          f"| raw {raw / 1e9:.2f} GB | zip {size / 1e9:.3f} GB | csv md5 {md5.hexdigest()} | {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(spec=spec, wells=len(nvs), errors=errs, curves_max=int(ncs.max()), vertices_mean=float(nvs.mean()),
                   vertices_max=int(nvs.max()), raw_bytes=raw, zip_bytes=size, csv_md5=md5.hexdigest(),
                   base_identity=f"{same}/{len(samp)}"), open(f"{out}/manifest.json", "w"), indent=1)
