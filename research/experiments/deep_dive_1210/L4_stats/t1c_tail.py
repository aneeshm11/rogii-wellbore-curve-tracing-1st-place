"""L4: heavy tail of the per-well score of submission 15 on b12 (how much of the reweighted loss sits in a few wells, and
what one catastrophic well does to a 300-well public mean)."""
import numpy as np, pandas as pd
from common import *
s = load("best15_f_0.35"); w = weights(by="mode")
loss = (1 - s.values) * w; L = loss.sum()
o = np.argsort(-loss)
print(f"reweighted loss {100*L:.2f} pt; wells with s < 0.5: {(s < 0.5).sum()} ({100*w[s.values < 0.5].sum():.1f} % of test weight) holding {100*loss[s.values < 0.5].sum()/L:.1f} % of the loss")
for k in (1, 3, 5, 10, 20, 40):
    print(f"worst {k:3d} wells (by weighted loss): {100*loss[o[:k]].sum():.2f} pt = {100*loss[o[:k]].sum()/L:.1f} % of the loss; modes {B12.loc[IDS[o[:k]], 'mode'].value_counts().to_dict()}")
print("one public well moving 0 -> 1 changes a 300-well mean by", round(100 / 300, 3), "pt")
q = np.percentile(s, [1, 5, 10, 25, 50]); print("per-well score percentiles 1/5/10/25/50:", np.round(q, 3))
# expected number of public wells (of 300, test mix) with s < 0.5 and < 0.2
for thr in (0.2, 0.5, 0.7):
    pm = {m: (s[B12.loc[IDS, 'mode'] == m] < thr).mean() for m in MODES}
    print(f"expected public wells with s < {thr}: {sum(300 * PM[m] * pm[m] for m in MODES):.1f}")
