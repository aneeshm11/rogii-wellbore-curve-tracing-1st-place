import numpy as np, pandas as pd, json, sys
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, store

def one(r):
    out = []
    try:
        z = np.asarray(json.loads(r["zone"])).reshape(-1, 4); n = len(z); used = [False] * n; bounds = []
        for i in range(n):
            if used[i]: continue
            g = [j for j in range(n) if not used[j] and abs(z[j, 0] - z[i, 0]) < 30 and abs(z[j, 2] - z[i, 2]) < 30]
            for j in g: used[j] = True
            g = sorted(g, key=lambda j: z[j, 1])
            for a, b in zip(g[:-1], g[1:]):
                if abs(z[a, 3] - z[b, 1]) <= 50: bounds.append((0.5 * (z[a, 3] + z[b, 1]), z[a, 0], z[a, 2]))
        if not bounds: return out
        st = store.open_store(r["id"]); rng = np.random.default_rng(0)
        for (yb, x0, x1) in bounds[:3]:
            for kind, y in (("seam", int(round(yb))), ("random", int(rng.integers(100, max(101, st.H - 100))))):
                img = st.crop(y - 12, y + 13, 0, st.W)
                ink = img.min(2) < 200
                full = ink.mean(1)                                   # ink share of each row over the full width
                xa, xb = int(max(0, x0)), int(min(st.W, x1))
                trk = ink[:, xa:xb].mean(1) if xb > xa + 10 else full
                out.append(dict(id=r["id"], mode=r["mode"], kind=kind, full_max=float(full.max()), full_min=float(full.min()), trk_max=float(trk.max()), trk_min=float(trk.min()),
                                full_c=float(full[12]), jump=float(np.abs(np.diff(full)).max()),
                                blank_run=int(max((len(s) for s in ''.join('1' if v < 0.02 else '0' for v in full).split('0')), default=0))))
        st.close()
    except Exception as e:
        pass
    return out

if __name__ == "__main__":
    w = data.wells_table(); w = w[w.n_zone >= 2].sample(700, random_state=0)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, w.to_dict("records"), chunksize=4)
    d = pd.DataFrame([x for r in res for x in r])
    pd.set_option("display.width", 220)
    print(len(d), "samples;", d.kind.value_counts().to_dict())
    print(d.groupby("kind")[["full_max", "full_min", "trk_max", "trk_min", "jump", "blank_run"]].quantile([.1, .5, .9]).round(3).to_string())
    for thr in (0.6, 0.8, 0.9):
        print(f"full-width line (row ink share >= {thr}) within +-12 rows: seam {float((d[d.kind=='seam'].full_max >= thr).mean()):.3f} | random {float((d[d.kind=='random'].full_max >= thr).mean()):.3f}")
    for k in (2, 4, 8):
        print(f"blank band >= {k} rows within +-12 rows: seam {float((d[d.kind=='seam'].blank_run >= k).mean()):.3f} | random {float((d[d.kind=='random'].blank_run >= k).mean()):.3f}")
    print("by mode, seam: full-width line >=0.8:", d[d.kind == 'seam'].groupby('mode').apply(lambda g: round(float((g.full_max >= 0.8).mean()), 3), include_groups=False).to_dict(),
          "| blank >= 4:", d[d.kind == 'seam'].groupby('mode').apply(lambda g: round(float((g.blank_run >= 4).mean()), 3), include_groups=False).to_dict())
