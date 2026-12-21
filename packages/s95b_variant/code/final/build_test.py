import os
import os, sys, json, time, csv, io, zipfile, hashlib, importlib.util
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, os.environ["RG_CODE"] + "/final"); sys.path.insert(0, os.environ["RG_CODE"] + "/final")
import l1lib as L
import variants_g1 as V

spec_ = importlib.util.spec_from_file_location("official_metric_g1", os.environ["RG_DATA"] + "/metric.py")
M = importlib.util.module_from_spec(spec_); sys.modules["official_metric_g1"] = M; spec_.loader.exec_module(M)
L.PRED = os.environ.get("BT_PRED", os.environ["RG_TMP"] + "/unused/best_test")
V.KM = L.load_scores(os.environ.get("BT_TABLE", os.environ["RG_TMP"] + "/unused/best_test/fused_fill.parquet"), os.environ.get("BT_COL", "f"))
ZONE = np.array([[-1e6, -1e6, 1e6, 1e6]])
S15 = os.environ.get("BT_REF", os.environ["RG_TMP"] + "/unused/s24_fuse5g/submission.csv.zip")
ALT = set()
if os.environ.get("BT_ALT_MODES"):
    _m = set(os.environ["BT_ALT_MODES"].split(","))
    ALT = {w for w, mo in V.MODE_OF.items() if mo in _m}
    _km2 = L.load_scores(os.environ["BT_ALT_TABLE"], os.environ.get("BT_ALT_COL", "f"))
    for w in ALT:
        if w in _km2:
            V.KM[w] = _km2[w]; L.PRED_OF[w] = os.environ["BT_ALT_PRED"]
if os.environ.get("BT_FIX_TABLE"):
    _kf = L.load_scores(os.environ["BT_FIX_TABLE"], os.environ.get("BT_FIX_COL", "f"))
    for _w in _kf:
        if _w in V.KM:
            V.KM[_w] = _kf[_w]; L.PRED_OF[_w] = os.environ["BT_FIX_PRED"]
    print(f"single-copy override: {sum(1 for _w in _kf if _w in V.KM)} wells", flush=True)
csv.field_size_limit(1 << 31)


def job(wid):
    if wid not in V.KM:
        return wid, "[]", 0, 0, "no candidates (empty well)"
    _, js, nv = V.build(wid)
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
    _, js, _ = V.build(wid)
    return wid, js


if __name__ == "__main__":
    spec, out = json.loads(sys.argv[1]), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    ids = pd.read_csv(os.environ["RG_DATA"] + "/sample_submission.csv", dtype={"id": str}).id.tolist()
    print(f"sample_submission ids {len(ids)} (unique {len(set(ids))}) | wells with candidates {len(V.KM)}", flush=True)
    samp = [w for w in ids if w not in ALT][::25]
    ref = {}
    with zipfile.ZipFile(S15) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
        for row in r:
            if row[0] in set(samp):
                ref[row[0]] = row[1]
    V.SPEC = {"tag": "base", "kind": "base"}
    with get_context("fork").Pool(8) as pool:
        got = dict(pool.map(base_job, samp, chunksize=1))
    same = sum(got[w] == ref.get(w) for w in samp)
    print(f"base frame vs uploaded submission 15: byte-identical {same}/{len(samp)} | {time.time() - t0:.0f}s", flush=True)
    if same != len(samp):
        sys.exit("base frame differs from submission 15: stop")
    V.SPEC = spec
    zpath = f"{out}/submission.csv.zip"
    nvs, ncs, errs, raw = [], [], [], 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, z.open("submission.csv", "w", force_zip64=True) as fh:
        w = io.TextIOWrapper(fh, encoding="utf-8", newline="")
        cw = csv.writer(w, lineterminator="\n"); cw.writerow(["id", "curves"])
        with get_context("fork").Pool(8) as pool:
            for wid, js, nv, nc, err in pool.imap(job, ids, chunksize=1):
                if js is None:
                    sys.exit(f"{wid}: {err}")
                if err:
                    errs.append((wid, err))
                cw.writerow([wid, js]); raw += len(js) + len(wid) + 4
                nvs.append(nv); ncs.append(nc)
        w.flush(); w.detach()
    nvs, ncs = np.array(nvs), np.array(ncs)
    size = os.path.getsize(zpath)
    md5 = hashlib.md5(open(zpath, "rb").read()).hexdigest()
    print(f"[{spec.get('tag')}] wells {len(nvs)} | errors {len(errs)} {errs[:3]} | curves max {ncs.max()} | vertices/well mean {nvs.mean():.0f} "
          f"max {nvs.max()} (limit 5,000,000) | raw {raw / 1e9:.2f} GB | zip {size / 1e9:.3f} GB | md5 {md5} | {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(spec=spec, wells=len(nvs), errors=errs, curves_max=int(ncs.max()), vertices_mean=float(nvs.mean()),
                   vertices_max=int(nvs.max()), raw_bytes=raw, zip_bytes=size, md5=md5,
                   base_identity=f"{same}/{len(samp)}"), open(f"{out}/manifest.json", "w"), indent=1)
