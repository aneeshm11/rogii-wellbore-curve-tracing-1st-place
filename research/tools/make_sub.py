"""CPU: window dumps of the test wells -> submission.csv.zip (checked against the metric's own input rules).

  bash cpu.sh 8 tools/make_sub.py <pred_dir> <out_zip> '<json: tau, col ("prob" | "s2"), use_mult, mult_tau, zmin>'
With col = "s2" the scores come from <pred_dir>/cands_s2.parquet (tools/stage2.py apply).
"""
import os, sys, json, time, zipfile
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, guard
import stage2

PRED, OUT = sys.argv[1], sys.argv[2]
KW = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
COL = KW.pop("col", "prob"); TAU = KW.pop("tau", 0.5); TAB = KW.pop("table", "cands_s2.parquet")
TABLE = None


def build(wid):
    p = f"{PRED}/{wid}.npz"
    if not os.path.exists(p):
        return wid, "[]", 0, 0, "missing"
    try:
        g = TABLE.get(wid) if TABLE is not None else None
        if TABLE is None:                                # raw model scores
            curves = infer.pack([infer.window_curves(w, tau=TAU, **{**stage2.DEC, **KW}) for w in infer.load_dump(p)])[:300]
        else:
            curves = stage2.well_curves(PRED, wid, g, COL, TAU, **KW)
        npts = sum(len(a) for c in curves for a in c)
        js = mt.curves_to_json(curves[:300])
        mt.M()._parse_curves(js, mt.M().ParticipantVisibleError, f"well {wid}")       # the metric's own validation
        if npts > 4_800_000:
            raise RuntimeError(f"{npts} points")
        return wid, js, len(curves), npts, "ok"
    except Exception as e:
        return wid, "[]", 0, 0, "ERR " + repr(e)[:200]


if __name__ == "__main__":
    sample = pd.read_csv("/workspace/rogii/data/sample_submission.csv", dtype={"id": str})
    if COL != "prob":
        t = pd.read_parquet(f"{PRED}/{TAB}")
        TABLE = {wid: g[["ya", "k", COL]] for wid, g in t.groupby("id")}
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(build, sample.id.tolist(), chunksize=4)
    st = pd.DataFrame(res, columns=["id", "curves", "n_curves", "n_pts", "status"])
    print(st.status.str[:3].value_counts().to_dict(), "| empty wells:", int((st.curves == "[]").sum()),
          "| curves/well mean %.1f max %d | pts/well mean %.0f max %d" % (st.n_curves.mean(), st.n_curves.max(), st.n_pts.mean(), st.n_pts.max()), flush=True)
    bad = st[st.status != "ok"]
    if len(bad):
        print(bad[["id", "status"]].head(20).to_string(), flush=True)
    sub = st[["id", "curves"]]
    assert list(sub.id) == list(sample.id)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    st.drop(columns=["curves"]).to_csv(OUT + ".stats.csv", index=False)
    print(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB, {len(sub)} wells, col {COL} tau {TAU} {KW}, {time.time() - t0:.0f}s", flush=True)
