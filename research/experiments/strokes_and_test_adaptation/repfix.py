"""12-19: repeated-track wells ('the same track printed side by side', period P px along x; table from dup/period.py).
Two label-free repairs on the window dicts (before decoding):
  1. unfold  - a candidate whose row centres flip between copies (>= JMIN consecutive-row jumps of a multiple of P) is folded into
               the copy that holds most of its rows;
  2. fill    - a window without any candidate >= tau gets its top candidate (>= floor) lifted to tau + 0.01 (as fill_table does);
  3. replicate - every candidate >= tau is copied into the other copies (shift k * P) unless a kept candidate already runs there;
               a replica is kept only if the image shows ink along it (store rows) at >= VER of the source's own ink rate.
Replicas outside the annotated copy are outside the evaluation zone and are ignored by the metric."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import store

D = "/workspace/scratch/dup"
REP = {}
JMIN = int(os.environ.get("RF_JMIN", 8)); VER = float(os.environ.get("RF_VER", 0.7)); REP_MIN = float(os.environ.get("RF_REP", 0.88)); REP2 = float(os.environ.get("RF_REP2", 9))      # second rule: weaker repetition without a rival shift
STAT = {}
MODE = os.environ.get("RF_MODE", "v4")
TRIM = float(os.environ.get("RF_TRIM", 30))
GUARD = os.environ.get("RF_GUARD", "")
TRIMSIDE = os.environ.get("RF_TRIMSIDE", "both")
TOP = int(os.environ.get("RF_TOP", 0)); RTAU = float(os.environ.get("RF_TAU2", 0))      # at most TOP curves per copy; further curves of a copy need a score >= RTAU
ONLY = set(open(os.environ["RF_ONLY"]).read().split()) if os.environ.get("RF_ONLY") else None      # optional list of wells to treat


def load():
    for f in ("period_b12.parquet", "period_test.parquet", "period_train.parquet"):
        p = f"{D}/{f}"
        if not os.path.exists(p):
            continue
        t = pd.read_parquet(p)
        ok = (((t.rep >= REP_MIN) & (t.other <= 0.6)) | ((t.rep >= REP2) & (t.other <= 0.35))) & (t.best_p <= 0.5 * t.W) & (t.best_p >= 150)
        for r in t[ok].itertuples():
            P = int(r.best_p); xo = int(r.x_off) if r.x_off == r.x_off else -1
            lines = [int(v) for v in str(getattr(r, "lines", "") or "").split(",") if v.strip().lstrip("-").isdigit()]
            res = [((l - 110 + P / 2) % P) - P / 2 for l in lines]
            near = [v for v in res if abs(v) <= 8]
            x_off = int(round(110 + float(np.median(near)))) if near else 110
            REP[r.id] = dict(P=P, W=int(r.W), x_off=x_off, ncop=max(1, int((int(r.W) - x_off + 0.15 * P) // P)))
    for p in [q for q in os.environ.get("RF_EXACT", "").split(",") if q]:                        # exact copies beside other tracks (dup/exact_rep.py)
        import json
        for w, v in json.load(open(p)).items(): REP[w] = v
    return REP


def _ink(img):
    return img.min(2) < 170


def _hit(ink, cx, rows, W):
    """share of the sampled rows with ink within 3 px of column cx (image rows = 2 * row index, 2 rows per cell)"""
    if len(rows) == 0:
        return 0.0
    idx = np.linspace(0, len(rows) - 1, min(len(rows), 240)).round().astype(int)
    r = rows[idx]; x = np.rint(cx[idx]).astype(int)
    ok = (x >= 3) & (x < W - 3)
    if ok.sum() < 20:
        return 0.0
    r = r[ok]; x = x[ok]; h = np.zeros(len(r), bool)
    for dy in (0, 1):
        yy = np.minimum(2 * r + dy, ink.shape[0] - 1)
        for dx in range(-3, 4):
            h |= ink[yy, x + dx]
    return float(h.mean())


def apply(wid, ws, tau, floor=0.05):
    info = REP[wid]; P = info["P"]; W = info["W"]; Pc = P / 2.0; x_off = info["x_off"]
    st = STAT.setdefault(wid, dict(unfolded=0, filled=0, replicas=0, rejected=0, dup=0))
    try:
        sto = store.open_store(wid)
    except Exception:
        sto = None
    out = []
    for w in ws:
        w = dict(w); n = len(w["prob"])
        if n == 0:
            out.append(w); continue
        lo = w["lo"].astype(np.int32).copy(); hi = w["hi"].astype(np.int32).copy(); prob = w["prob"].astype(np.float32).copy()
        cop = np.zeros(n, np.int64); jmp = np.zeros(n, np.int64)
        fill_k = int(np.argmax(prob)) if (prob.max() < tau and prob.max() >= floor) else -1
        if fill_k < 0 and int((prob >= tau).sum()) == 1 and abs(float(prob.max()) - (tau + 0.01)) < 1e-5:
            fill_k = int(np.argmax(prob))                         # test tables: the fill was already applied (top candidate lifted to tau + 0.01)
        for k in range(n):
            r = np.flatnonzero(lo[k] >= 0)
            if len(r) < 4:
                continue
            c = (lo[k, r] + hi[k, r]) / 2.0
            d = np.diff(c); kk = np.rint(d / Pc)
            J = int(((kk != 0) & (np.abs(d - kk * Pc) <= 0.15 * Pc)).sum())
            if x_off >= 0:
                m = np.floor((2.0 * c + 1.0 - x_off) / P).astype(np.int64)
            else:
                m = np.rint((c - np.median(c)) / Pc).astype(np.int64)
            vals, cnt = np.unique(m, return_counts=True); mstar = int(vals[np.argmax(cnt)])
            jmp[k] = J
            if J >= JMIN and MODE != "all" and (MODE not in ("v4", "umin") or k == fill_k):
                tgt = 0 if (MODE in ("v3", "v4", "umin") and x_off >= 0) else mstar
                sh = np.rint((m - tgt) * Pc).astype(np.int32)
                lo[k, r] -= sh; hi[k, r] -= sh; st["unfolded"] += 1; mstar = tgt; jmp[k] = 0
            cop[k] = mstar
        if prob.max() < tau and prob.max() >= floor:
            prob[int(np.argmax(prob))] = tau + 0.01; st["filled"] += 1
        if TOP or RTAU:                                          # scans with a repeated track: annotators trace fewer curves per copy than elsewhere
            kk_ = np.flatnonzero(prob >= tau)
            for b_ in np.unique(cop[kk_]):
                q_ = kk_[cop[kk_] == b_]; q_ = q_[np.argsort(-prob[q_], kind="stable")]
                if x_off >= 150 and b_ < 0: continue
                for j_, k_ in enumerate(q_):
                    if j_ > 0 and ((TOP and j_ >= TOP) or (RTAU and prob[k_] < RTAU)): prob[k_] = 0.0; st["capped"] = st.get("capped", 0) + 1
        keep = np.flatnonzero(prob >= tau)
        if GUARD and x_off >= 0:                                 # the model's own curves in copies >= 1 must not reach the padded zone of the copy to their left
            for k in keep:
                b_ = int(cop[k])
                if b_ >= 1:
                    bad = (lo[k] >= 0) & (2 * lo[k] < x_off + b_ * P + TRIM)
                    if GUARD == "both":
                        pass
                    if bad.any() and (lo[k] >= 0).sum() - bad.sum() >= 25:
                        st["guard_rows"] = st.get("guard_rows", 0) + int(bad.sum()); lo[k, bad] = -1; hi[k, bad] = -1
                if GUARD == "both" and b_ <= info["ncop"] - 2:
                    bad = (lo[k] >= 0) & (2 * hi[k] + 1 > x_off + (b_ + 1) * P - TRIM)
                    if bad.any() and (lo[k] >= 0).sum() - bad.sum() >= 25:
                        st["guard_rows"] = st.get("guard_rows", 0) + int(bad.sum()); lo[k, bad] = -1; hi[k, bad] = -1
        ink = None
        if sto is not None and len(keep):
            try:
                ink = _ink(sto.rows(int(w["ya"]), min(int(w["ya"]) + 2 * lo.shape[1], sto.shape[0])))
            except Exception:
                ink = None
        add = []
        donor = None
        if len(keep):                                            # the copy the model is most sure about gives its kept set to the others
            tot = {}
            for k in keep:
                tot[int(cop[k])] = tot.get(int(cop[k]), 0.0) + float(prob[k])
            donor = max(tot, key=tot.get)
        nonempty = set(int(cop[k]) for k in keep)
        for k in (keep if MODE not in ("umin", "fold") else []):
            if MODE == "donor" and int(cop[k]) != donor:
                continue
            r = np.flatnonzero(lo[k] >= 0)
            if len(r) < 10 or (MODE == "v4" and jmp[k] >= JMIN):
                continue
            if x_off >= 150 and int(cop[k]) < 0:                    # a curve left of the first copy belongs to another track
                continue
            cx = lo[k, r] + hi[k, r] + 0.5                      # centre in px
            h0 = _hit(ink, cx, r, W) if ink is not None else 1.0
            for s in range(-12, 13):
                if s == 0 or not (0 <= int(cop[k]) + s < info["ncop"]):
                    continue
                if MODE in ("v3", "v4") and s < 0 and (int(cop[k]) + s) in nonempty:
                    continue
                shc = int(round(s * Pc)); x2 = cx + 2 * shc
                if ((x2 >= 8) & (x2 <= W - 8)).mean() < 0.95:
                    continue
                if x_off >= 0 and (x2.min() < x_off - 12):
                    continue
                # an existing kept candidate (or an accepted replica) already runs there?
                l2 = lo[k].copy(); h2 = hi[k].copy(); l2[r] += shc; h2[r] += shc
                taken = False
                for j in list(keep) + [a[0] for a in add]:
                    lj, hj = (lo[j], hi[j]) if isinstance(j, (int, np.integer)) else j
                    both = (lj >= 0) & (l2 >= 0)
                    if both.sum() >= 0.5 * len(r) and (np.abs((lj[both] + hj[both]) - (l2[both] + h2[both])) <= 6).mean() >= 0.6:
                        taken = True; break
                if taken:
                    st["dup"] += 1; continue
                if ink is not None:
                    h1 = _hit(ink, x2, r, W)
                    if h0 < 0.3 or h1 < VER * h0:
                        st["rejected"] += 1; continue
                if TRIM > 0 and x_off >= 0:                       # edge guard: a replica must not reach the padded zone of a neighbouring copy
                    b_ = int(cop[k]) + s; xl = x_off + b_ * P + TRIM; xr = x_off + (b_ + 1) * P - TRIM
                    bad = (l2 >= 0) & (((2 * l2 < xl) & (b_ >= 1)) if TRIMSIDE == "left" else ((2 * l2 < xl) | (2 * h2 + 1 > xr)))
                    if bad.any():
                        st["trim_rows"] = st.get("trim_rows", 0) + int(bad.sum())
                        l2 = l2.copy(); h2 = h2.copy(); l2[bad] = -1; h2[bad] = -1
                    if (l2 >= 0).sum() < 25:
                        st["rejected"] += 1; continue
                add.append(((l2, h2), int(k)))
        if add:
            src = np.array([a[1] for a in add])
            for key, v in list(w.items()):
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n and key not in ("zcol",):
                    w[key] = np.concatenate([v, v[src]], 0)
            lo = np.concatenate([lo, np.stack([a[0][0] for a in add])], 0); hi = np.concatenate([hi, np.stack([a[0][1] for a in add])], 0)
            prob = np.concatenate([prob, prob[src] - 1e-4]); st["replicas"] += len(add)
        w["lo"] = np.clip(lo, -1, 32000).astype(np.int16); w["hi"] = np.clip(hi, -1, 32000).astype(np.int16); w["prob"] = prob.astype(np.float32)
        w["lo"][lo < 0] = -1
        out.append(w)
    if sto is not None:
        sto.close()
    try:
        import json
        with open(f"{D}/repfix_stat.jsonl", "a") as f:
            f.write(json.dumps(dict(id=wid, P=P, x_off=x_off, ncop=info["ncop"], windows=len(ws), **st)) + "\n")
    except Exception:
        pass
    return out
