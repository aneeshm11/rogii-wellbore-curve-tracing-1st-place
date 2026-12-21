"""CPU: dumps made on s-times enlarged scans (cfg zoom) -> ordinary dumps in the coordinates of the original scan.
  bash cpu.sh 8 tools/unscale_dump.py <zoomed_dump_dir> <out_dir> [s=2]
With s = 2 an original 1600-row window is two model windows. Their candidates are linked through the rows both
model windows saw; a linked pair becomes one candidate of the original window, an unlinked one keeps its half.
Rows: one enlarged stride-2 row is one original pixel row, pairs of them make an original stride-2 row (union of the two
runs); columns: an enlarged cell is one original pixel column, c // 2 is the original cell."""
import os, sys, time
import numpy as np
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer

SRC, OUT = sys.argv[1], sys.argv[2]
S = int(sys.argv[3]) if len(sys.argv) > 3 else 2
assert S == 2, "only a zoom of 2 is implemented"
WIN = 1600


def rows2(lo, hi):
    """(n, 2R) enlarged rows -> (n, R) original stride-2 rows (cells of 2 original px)."""
    n, R2 = lo.shape
    if R2 % 2:
        lo = np.concatenate([lo, -np.ones((n, 1), lo.dtype)], 1); hi = np.concatenate([hi, -np.ones((n, 1), hi.dtype)], 1)
    a_lo, b_lo = lo[:, 0::2].astype(np.int32), lo[:, 1::2].astype(np.int32); a_hi, b_hi = hi[:, 0::2].astype(np.int32), hi[:, 1::2].astype(np.int32)
    pa, pb = a_lo >= 0, b_lo >= 0
    l = np.where(pa & pb, np.minimum(a_lo, b_lo), np.where(pa, a_lo, b_lo)); h = np.where(pa & pb, np.maximum(a_hi, b_hi), np.where(pa, a_hi, b_hi))
    return np.where(pa | pb, l // 2, -1).astype(np.int16), np.where(pa | pb, h // 2, -1).astype(np.int16)


def one(wid):
    try:
        ws = infer.load_dump(f"{SRC}/{wid}.npz")
        by = {}
        for w in ws:
            by.setdefault(w["ya"] // (WIN * S), []).append(w)
        out = dict(ya=[], yb=[], n=[], R=[], prob=[], msc=[], lo=[], hi=[], mult=[], qual=[], zfrac=[], src=[], endr=[], zcol=[], plo=[], phi=[], PR=[])
        Mm = max((w["mult"].shape[1] for w in ws), default=1)
        nz = max((len(w["zcol"]) for w in ws if "zcol" in w), default=0)
        for j in sorted(by):
            hs = sorted(by[j], key=lambda w: w["ya"])
            ya = j * WIN; yb = hs[-1]["yb"] // S
            ids, nch = infer.link_chains_overlap(hs, tau_link=0.0)
            Rv = [w["lo"].shape[1] for w in hs]; tot = sum(Rv)
            r0 = hs[0]["plo"].shape[1] // 2 if "plo" in hs[0] else 0
            chains = {}
            for hi_, (w, cid) in enumerate(zip(hs, ids)):
                for k in range(len(w["prob"])):
                    chains.setdefault(int(cid[k]) if cid[k] >= 0 else -(hi_ * 100000 + k + 1), []).append((hi_, k))
            n = len(chains)
            LO = -np.ones((n, tot), np.int16); HI = -np.ones((n, tot), np.int16); ER = np.zeros((n, tot), np.uint8)
            prob = np.zeros(n, np.float32); msc = np.zeros(n, np.float32); qual = np.zeros(n, np.float32); zfr = np.ones(n, np.float32); mult = np.zeros((n, Mm), np.float32)
            PL = -np.ones((n, 4 * r0), np.int16); PH = -np.ones((n, 4 * r0), np.int16)      # enlarged context rows: r0 above the first half, r0 below the last
            off = np.concatenate([[0], np.cumsum(Rv)])
            for i, (c, mem) in enumerate(chains.items()):
                for hi_, k in mem:
                    w = hs[hi_]
                    LO[i, off[hi_]: off[hi_ + 1]] = w["lo"][k]; HI[i, off[hi_]: off[hi_ + 1]] = w["hi"][k]; ER[i, off[hi_]: off[hi_ + 1]] = w["endr"][k]
                    if r0 and hi_ == 0:
                        PL[i, r0: 2 * r0] = w["plo"][k][:r0]; PH[i, r0: 2 * r0] = w["phi"][k][:r0]               # the r0 enlarged rows just above the window
                    if r0 and hi_ == len(hs) - 1 and len(hs) == S:
                        PL[i, 2 * r0: 3 * r0] = w["plo"][k][r0:]; PH[i, 2 * r0: 3 * r0] = w["phi"][k][r0:]       # ... and just below it
                pp = np.array([hs[a]["prob"][b] for a, b in mem], np.float64)
                prob[i] = float(pp.mean()) if len(mem) == len(hs) else float(pp.mean())
                msc[i] = float(np.mean([hs[a]["msc"][b] for a, b in mem])); qual[i] = float(np.mean([hs[a]["qual"][b] for a, b in mem]))
                zfr[i] = float(np.min([hs[a]["zfrac"][b] for a, b in mem]))
                for a, b in mem:
                    mm = hs[a]["mult"][b]; mult[i, :len(mm)] += mm / len(mem)
            lo, hi = rows2(LO, HI) if n else (np.zeros((0, (tot + 1) // 2), np.int16), np.zeros((0, (tot + 1) // 2), np.int16))
            R = (tot + 1) // 2
            if n:
                e2 = ER if tot % 2 == 0 else np.concatenate([ER, np.zeros((n, 1), np.uint8)], 1)
                er = np.maximum(e2[:, 0::2], e2[:, 1::2])
                pl, ph = rows2(PL, PH)                       # (n, 2 r0): [r0/2 pad | r0/2 above | r0/2 below | r0/2 pad] in original stride-2 rows
            else:
                er = np.zeros((0, R), np.uint8); pl = np.zeros((0, 2 * r0), np.int16); ph = np.zeros((0, 2 * r0), np.int16)
            out["ya"].append(ya); out["yb"].append(yb); out["n"].append(n); out["R"].append(R); out["PR"].append(2 * r0)
            out["prob"].append(prob); out["msc"].append(msc); out["qual"].append(qual); out["zfrac"].append(zfr); out["mult"].append(mult)
            out["lo"].append(lo.reshape(-1)); out["hi"].append(hi.reshape(-1)); out["endr"].append(er.reshape(-1)); out["src"].append(np.zeros(n, np.int8))
            out["plo"].append(pl.reshape(-1)); out["phi"].append(ph.reshape(-1))
            if nz:
                z = np.mean([np.asarray(w["zcol"], np.float32) for w in hs if "zcol" in w and len(w["zcol"]) == nz], 0)
                z = z[: (nz // 2) * 2].reshape(-1, 2).mean(1)
                out["zcol"].append(z.astype(np.float16))
        cat = lambda k, dt: np.concatenate(out[k]).astype(dt) if out[k] else np.zeros(0, dt)
        zl = max((len(z) for z in out["zcol"]), default=0)
        zc = np.stack([np.pad(z, (0, zl - len(z))) for z in out["zcol"]]) if len(out["zcol"]) == len(out["ya"]) and zl else np.zeros((0, 0), np.float16)
        os.makedirs(OUT, exist_ok=True)
        tmp = f"{OUT}/{wid}.npz.part.npz"
        np.savez_compressed(tmp, ya=np.asarray(out["ya"], np.int64), yb=np.asarray(out["yb"], np.int64), n=np.asarray(out["n"], np.int64), R=np.asarray(out["R"], np.int64),
                            prob=cat("prob", np.float32), msc=cat("msc", np.float32), lo=cat("lo", np.int16), hi=cat("hi", np.int16),
                            mult=(np.concatenate(out["mult"]) if out["mult"] else np.zeros((0, Mm))).astype(np.float16), qual=cat("qual", np.float32), zfrac=cat("zfrac", np.float32),
                            src=cat("src", np.int8), endr=cat("endr", np.uint8), zcol=zc, plo=cat("plo", np.int16), phi=cat("phi", np.int16), PR=np.asarray(out["PR"], np.int64))
        os.replace(tmp, f"{OUT}/{wid}.npz")
        nin = sum(len(w["prob"]) for w in ws)
        return wid, nin, int(sum(out["n"])), None
    except Exception:
        import traceback
        return wid, -1, 0, traceback.format_exc()[-500:]


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    bad = [r for r in res if r[1] < 0]
    print(f"{len(ids)} wells | half-window candidates {sum(r[1] for r in res if r[1] >= 0)} -> window candidates {sum(r[2] for r in res)} | errors {len(bad)} | {time.time() - t0:.0f}s")
    if bad: print(bad[0][3])
    if not bad: open(f"{OUT}/DONE", "w").write("ok")
