"""Are bundle regions drawn in a few EXACT colours (digital-born logs)?  Per predicted bundle region: non-white pixels,
how many distinct RGB values cover 90 / 98 % of them, share of pure-grey ink (grid / black strands) against coloured ink.
  bash cpu.sh 8 exact_colors.py <regions_ok.parquet> <out.parquet> [max regions per well = 6]"""
import sys, os
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store
REG, OUT = sys.argv[1], sys.argv[2]; NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 6
R = pd.read_parquet(REG)
def one(g):
    wid, q = g; out = []
    try:
        q = q.sample(min(NMAX, len(q)), random_state=0)
        with store.open_store(wid) as st:
            for r in q.itertuples():
                img = st.crop(int(r.ya), min(st.H, int(r.ya) + 1600), int(r.x0), int(r.x1)).reshape(-1, 3).astype(np.int32)
                ink = img[(img.min(1) < 235)]                                    # not white / near white
                if len(ink) < 200: continue
                code = ink[:, 0] * 65536 + ink[:, 1] * 256 + ink[:, 2]; u, c = np.unique(code, return_counts=True); o = np.argsort(-c); cs = np.cumsum(c[o]) / c.sum()
                n90 = int(np.searchsorted(cs, 0.90) + 1); n98 = int(np.searchsorted(cs, 0.98) + 1)
                sat = ink.max(1) - ink.min(1); top = u[o[:12]]; tc = c[o[:12]]
                out.append(dict(id=wid, ya=int(r.ya), x0=int(r.x0), n_ink=len(ink), n_colors=len(u), n90=n90, n98=n98, sat_share=float((sat > 60).mean()),
                                top=[(int(t >> 16), int((t >> 8) & 255), int(t & 255), round(float(k / c.sum()), 3)) for t, k in zip(top[:8], tc[:8])]))
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:120]))
    return out
if __name__ == '__main__':
    with get_context('fork').Pool(8) as pool:
        res = pool.map(one, list(R.groupby('id')), chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d = d[d.ya >= 0]; d['top'] = d.top.astype(str); d.to_parquet(OUT)
    w = d.groupby('id').agg(n98=('n98', 'median'), n90=('n90', 'median'), ncol=('n_colors', 'median'), sat=('sat_share', 'median'))
    print(f"{len(d)} regions in {len(w)} wells | wells where 98 % of the ink is in <= 8 exact colours: {(w.n98 <= 8).mean():.3f} | <= 12: {(w.n98 <= 12).mean():.3f} | <= 20: {(w.n98 <= 20).mean():.3f} | <= 40: {(w.n98 <= 40).mean():.3f}")
    print(f"per well: distinct colours median {w.ncol.median():.0f} (quartiles {w.ncol.quantile([.25, .75]).tolist()}) | colours for 90 % of the ink: median {w.n90.median():.0f} | saturated share of ink: median {w.sat.median():.2f}, wells with < 5 % saturated ink: {(w.sat < 0.05).mean():.3f}")
    print(d.sample(4, random_state=1)[['id', 'n_colors', 'n90', 'n98', 'sat_share', 'top']].to_string(index=False)[:1400])
