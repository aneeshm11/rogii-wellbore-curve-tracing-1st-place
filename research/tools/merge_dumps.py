"""CPU: consensus merge of window candidates from several models and / or test-time views.

  bash cpu.sh 8 tools/merge_dumps.py <out_dir> '{"f_min":0.6,"views":[1,1]}' <pred_dir_A> [<pred_dir_B> ...]

Every (dump folder, view) is one "member". Per window the members' candidates are clustered one-to-one: a candidate
joins the cluster whose representative it traces (row-wise tolerant F >= f_min, Hungarian per member), otherwise it
starts a cluster. Two candidates of the SAME member never share a cluster, so genuine coincident curves survive.
A cluster becomes one candidate: geometry of its most confident member, score = mean member score with 0 for members
that did not see it. Per-member scores are kept (`ens_p`) for the second stage.
Pooling the candidates instead (all members' candidates side by side) cannot be re-scored: the two copies of one curve
get opposite labels with identical features.
"""
import os, sys, json, time
import numpy as np
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer

OUT = sys.argv[1]
KW = json.loads(sys.argv[2])
DIRS = sys.argv[3:]
F_MIN = KW.get("f_min", 0.6)
VIEWS = KW.get("views", [1] * len(DIRS))
GEO = KW.get("geo", "best")            # "best": geometry of the most confident member | "mean": row-wise consensus of the members
GEO_TOL = KW.get("geo_tol", 3.0)       # cells: a member further than this from the representative in a row is ignored there
MATCH = KW.get("match", "prob")        # "prob": confidence-aware pairing; "f": overlap only
AGG = KW.get("agg", "mean")            # cluster score: mean over members (missing = 0) | max
REP = KW.get("rep", "conf")              # geometry of a cluster: "conf" = its most confident member | "first" = the first member (in the order of the
                                       # dump folders) that saw it: list the stronger pipeline first
ANCHOR = KW.get("anchor", False)       # keep only the first member's candidates, with its own score and geometry; the other
                                       # members only contribute their scores as second-stage features (they cannot add junk)
M = int(sum(VIEWS))


def cross_overlap(loA, hiA, loB, hiB, tol=2):
    loA = loA.astype(np.float32); hiA = hiA.astype(np.float32); loB = loB.astype(np.float32); hiB = hiB.astype(np.float32)
    pa = loA >= 0; pb = loB >= 0
    d = np.maximum(0.0, np.maximum(loA[:, None, :] - hiB[None, :, :], loB[None, :, :] - hiA[:, None, :]))
    near = pa[:, None, :] & pb[None, :, :] & (d <= tol)
    cnt = near.sum(-1).astype(np.float64)
    ca = cnt / np.maximum(1, pa.sum(-1)).astype(np.float64)[:, None]; cb = cnt / np.maximum(1, pb.sum(-1)).astype(np.float64)[None, :]
    return 2 * ca * cb / np.maximum(ca + cb, 1e-9)


def merge_window(members):
    """members: list (len M) of None or dict(prob, lo, hi, msc, qual, zfrac, mult, endr) of one window."""
    cl = []                                     # clusters: dict(mem={m: k}, rep=(m, k), p=[M], f=[...])
    for m, w in enumerate(members):
        if w is None or len(w["prob"]) == 0:
            continue
        if ANCHOR and m > 0 and not cl:
            continue
        n = len(w["prob"])
        free = np.ones(n, bool)
        if cl:
            rl = np.stack([members[c["rep"][0]]["lo"][c["rep"][1]] for c in cl]); rh = np.stack([members[c["rep"][0]]["hi"][c["rep"][1]] for c in cl])
            F = cross_overlap(rl, rh, w["lo"], w["hi"])
            # A strong candidate and its weak near-copy overlap a cluster equally well: among the admissible pairings
            # (F >= f_min) first pair as many as possible, then pair candidates of similar confidence.
            rp = np.array([members[c["rep"][0]]["prob"][c["rep"][1]] for c in cl], np.float64)
            U = np.where(F >= F_MIN, 2.0 - np.abs(rp[:, None] - w["prob"][None, :].astype(np.float64)) + 0.1 * F, 0.0) if MATCH == "prob" else F
            rr, cc = linear_sum_assignment(-U)
            for r, c in zip(rr, cc):
                if F[r, c] >= F_MIN:
                    cl[r]["mem"][m] = int(c); cl[r]["p"][m] = float(w["prob"][c]); cl[r]["f"].append(float(F[r, c])); free[c] = False
                    if not ANCHOR and REP == "conf" and w["prob"][c] > members[cl[r]["rep"][0]]["prob"][cl[r]["rep"][1]]:
                        cl[r]["rep"] = (m, int(c))
        if ANCHOR and m > 0:
            continue
        for k in np.flatnonzero(free):
            p = np.zeros(M, np.float32); p[m] = float(w["prob"][k])
            cl.append(dict(mem={m: int(k)}, rep=(m, int(k)), p=p, f=[]))
    return cl


def consensus_rows(members, c, tol=3.0):
    """Row-wise consensus geometry of a cluster: in every row average the intervals of the members that are present and
    agree with the representative (within `tol` cells); rows the representative lacks are filled when at least half of
    the other members have them and agree with each other. Averages out the members' independent 1-3 px deviations."""
    m0, k0 = c["rep"]
    lo0 = members[m0]["lo"][k0].astype(np.float32); hi0 = members[m0]["hi"][k0].astype(np.float32)
    others = [(a, b) for a, b in c["mem"].items() if a != m0]
    if not others:
        return members[m0]["lo"][k0], members[m0]["hi"][k0]
    L = np.stack([lo0] + [members[a]["lo"][b].astype(np.float32) for a, b in others]); H = np.stack([hi0] + [members[a]["hi"][b].astype(np.float32) for a, b in others])
    pres = L >= 0
    d = np.maximum(0.0, np.maximum(L - H[0][None], L[0][None] - H))            # distance of every member's interval to the representative's
    agree = pres & pres[0][None] & (d <= tol)
    agree[0] = pres[0]
    n = agree.sum(0)
    lo = np.where(n > 0, (L * agree).sum(0) / np.maximum(n, 1), -1.0); hi = np.where(n > 0, (H * agree).sum(0) / np.maximum(n, 1), -1.0)
    # rows without the representative: the other members' agreement
    if len(others) >= 2:
        po = pres[1:]; no = po.sum(0)
        cen = np.where(po, (L[1:] + H[1:]) / 2, np.nan)
        with np.errstate(all="ignore"):
            spread = np.nanmax(cen, 0) - np.nanmin(cen, 0)
        fill = (~pres[0]) & (no >= max(2, (len(others) + 1) // 2)) & (spread <= 2 * tol)
        lo = np.where(fill, (np.where(po, L[1:], 0).sum(0)) / np.maximum(no, 1), lo); hi = np.where(fill, (np.where(po, H[1:], 0).sum(0)) / np.maximum(no, 1), hi)
    return np.rint(lo).astype(np.int16), np.rint(hi).astype(np.int16)


def pair_rows(members, c, mode, tol=3.0):
    """Geometry of a cluster from the agreement / disagreement of its members, row by row.
    union: where the representative and another member are both present and within `tol` cells, the run is the union of
           their runs (the models disagree by a cell or two -> both hypotheses are swept); presence = the representative's
    union_p: as union, and rows that only another member has are added
    inter_p: the representative's runs, but only in rows where every member that saw the candidate is present
    union_inter: union geometry, presence only where all members are present"""
    m0, k0 = c["rep"]
    lo0 = members[m0]["lo"][k0].astype(np.int32); hi0 = members[m0]["hi"][k0].astype(np.int32)
    others = [(a, b) for a, b in c["mem"].items() if a != m0]
    lo = lo0.copy(); hi = hi0.copy(); p0 = lo0 >= 0
    allp = p0.copy(); anyp = p0.copy()
    for a, b in others:
        l1 = members[a]["lo"][b].astype(np.int32); h1 = members[a]["hi"][b].astype(np.int32); p1 = l1 >= 0
        allp &= p1; anyp |= p1
        if mode in ("union", "union_p", "union_inter"):
            d = np.maximum(0, np.maximum(lo - h1, l1 - hi))
            ok = (lo >= 0) & p1 & (d <= tol)
            lo = np.where(ok, np.minimum(lo, l1), lo); hi = np.where(ok, np.maximum(hi, h1), hi)
            if mode == "union_p":
                add = (lo < 0) & p1
                lo = np.where(add, l1, lo); hi = np.where(add, h1, hi)
    if mode in ("inter_p", "union_inter"):
        lo = np.where(allp, lo, -1); hi = np.where(allp, hi, -1)
    return lo.astype(np.int16), hi.astype(np.int16)


def one(wid):
    try:
        mem_w = []                               # per member: {ya: window dict}
        zc_by_ya = {}
        for d, nv in zip(DIRS, VIEWS):
            ws = infer.load_dump(f"{d}/{wid}.npz")
            for v in range(nv):
                dd = {}
                for w in ws:
                    sel = np.flatnonzero(np.asarray(w["src"]) == v)
                    dd[w["ya"]] = dict(ya=w["ya"], yb=w["yb"], prob=w["prob"][sel], lo=w["lo"][sel], hi=w["hi"][sel], msc=w["msc"][sel], qual=w["qual"][sel],
                                       zfrac=w["zfrac"][sel], mult=w["mult"][sel], endr=w["endr"][sel])
                    if "plo" in w:
                        dd[w["ya"]]["plo"] = w["plo"][sel]; dd[w["ya"]]["phi"] = w["phi"][sel]
                mem_w.append(dd)
            if "zcol" in ws[0] if ws else False:
                for w in ws:
                    zc_by_ya.setdefault(w["ya"], w["zcol"])
        yas = sorted(set().union(*[set(d.keys()) for d in mem_w]))
        out = dict(ya=[], yb=[], n=[], R=[], prob=[], msc=[], lo=[], hi=[], mult=[], qual=[], zfrac=[], src=[], endr=[], ens_p=[], ens_f=[], zcol=[], plo=[], phi=[], PR=[])
        PRW = max((w["plo"].shape[1] for d in mem_w for w in d.values() if "plo" in w), default=0)      # context rows per candidate (0: none of the members has them)
        Mmult = max(max((w["mult"].shape[1] for w in d.values()), default=1) for d in mem_w)
        for ya in yas:
            members = [d.get(ya) for d in mem_w]
            ref = next(w for w in members if w is not None)
            R = ref["lo"].shape[1]
            members = [w if (w is not None and w["lo"].shape[1] == R) else None for w in members]
            if KW.get("only") is not None:          # diagnostic: one member alone
                members = [w if j == KW["only"] else None for j, w in enumerate(members)]
            cl = merge_window(members)
            out["ya"].append(ya); out["yb"].append(ref["yb"]); out["n"].append(len(cl)); out["R"].append(R); out["PR"].append(PRW)
            if ya in zc_by_ya: out["zcol"].append(np.asarray(zc_by_ya[ya], np.float16))
            for c in cl:
                m, k = c["rep"]; w = members[m]
                if PRW:
                    # context rows of the representative; if it was dumped without them, of any member that has them
                    src_ = w if "plo" in w and w["plo"].shape[1] == PRW else next((members[a] for a in c["mem"] if "plo" in members[a] and members[a]["plo"].shape[1] == PRW), None)
                    kk = k if src_ is w else (c["mem"][next(a for a in c["mem"] if members[a] is src_)] if src_ is not None else -1)
                    out["plo"].append(src_["plo"][kk] if src_ is not None else np.full(PRW, -1, np.int16)); out["phi"].append(src_["phi"][kk] if src_ is not None else np.full(PRW, -1, np.int16))
                out["prob"].append(float(c["p"][0]) if ANCHOR else (float(c["p"].max()) if (KW.get("only") is not None or AGG == "max") else float(c["p"].mean())))
                if GEO == "mean" and len(c["mem"]) > 1:
                    glo, ghi = consensus_rows(members, c, GEO_TOL)
                elif GEO in ("union", "union_p", "inter_p", "union_inter") and len(c["mem"]) > 1:
                    glo, ghi = pair_rows(members, c, GEO, GEO_TOL)
                else:
                    glo, ghi = w["lo"][k], w["hi"][k]
                out["lo"].append(glo); out["hi"].append(ghi); out["endr"].append(w["endr"][k])
                out["msc"].append(float(np.mean([members[a]["msc"][b] for a, b in c["mem"].items()])))
                out["qual"].append(float(np.mean([members[a]["qual"][b] for a, b in c["mem"].items()])))
                out["zfrac"].append(float(np.min([members[a]["zfrac"][b] for a, b in c["mem"].items()])))
                mu = np.zeros(Mmult, np.float32); mm = w["mult"][k]; mu[:len(mm)] = mm
                if len(mm) < Mmult and len(mm) == 1: mu[0] = 1.0
                out["mult"].append(mu); out["src"].append(0)
                out["ens_p"].append(c["p"]); out["ens_f"].append(float(np.mean(c["f"])) if c["f"] else 1.0)
        nc = len(out["prob"])
        os.makedirs(OUT, exist_ok=True)
        tmp = f"{OUT}/{wid}.npz.part.npz"
        np.savez_compressed(tmp, ya=np.asarray(out["ya"], np.int64), yb=np.asarray(out["yb"], np.int64), n=np.asarray(out["n"], np.int64), R=np.asarray(out["R"], np.int64),
                            prob=np.asarray(out["prob"], np.float32), msc=np.asarray(out["msc"], np.float32),
                            lo=np.concatenate([a.reshape(-1) for a in out["lo"]]).astype(np.int16) if nc else np.zeros(0, np.int16),
                            hi=np.concatenate([a.reshape(-1) for a in out["hi"]]).astype(np.int16) if nc else np.zeros(0, np.int16),
                            mult=(np.stack(out["mult"]) if nc else np.zeros((0, 1))).astype(np.float16), qual=np.asarray(out["qual"], np.float32),
                            zfrac=np.asarray(out["zfrac"], np.float32), src=np.asarray(out["src"], np.int8),
                            endr=np.concatenate([a.reshape(-1) for a in out["endr"]]).astype(np.uint8) if nc else np.zeros(0, np.uint8),
                            ens_p=(np.stack(out["ens_p"]) if nc else np.zeros((0, M))).astype(np.float16), ens_f=np.asarray(out["ens_f"], np.float32),
                            zcol=np.stack(out["zcol"]) if len(out["zcol"]) == len(out["ya"]) and len(out["ya"]) and len(set(len(z) for z in out["zcol"])) == 1 else np.zeros((0, 0), np.float16),
                            plo=np.concatenate(out["plo"]).astype(np.int16) if (PRW and nc) else np.zeros(0, np.int16),
                            phi=np.concatenate(out["phi"]).astype(np.int16) if (PRW and nc) else np.zeros(0, np.int16), PR=np.asarray(out["PR"], np.int64))
        os.replace(tmp, f"{OUT}/{wid}.npz")
        n_in = sum(len(w["prob"]) for d in mem_w for w in d.values())
        full = sum(1 for p in out["ens_p"] if (p > 0).all())
        return wid, n_in, nc, full
    except Exception:
        import traceback
        return wid, -1, 0, traceback.format_exc()[-400:]


if __name__ == "__main__":
    t0 = time.time()
    sets = [set(f[:-4] for f in os.listdir(d) if f.endswith(".npz") and ".part" not in f) for d in DIRS]
    ids = sorted(set.intersection(*sets))
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    bad = [r for r in res if r[1] < 0]
    ok = [r for r in res if r[1] >= 0]
    print(f"{len(ids)} wells, members {M} | candidates in {sum(r[1] for r in ok)} -> clusters {sum(r[2] for r in ok)} | seen by all members {sum(r[3] for r in ok)}"
          f" | errors {len(bad)} | {time.time() - t0:.0f}s")
    if bad: print(bad[0][3])
