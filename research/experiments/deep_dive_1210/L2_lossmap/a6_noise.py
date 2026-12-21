"""L2 lens: per-well difference SD between submission 15 and other pipelines (proxy for cross-team board noise)."""
import pandas as pd, numpy as np
v = pd.read_parquet('/workspace/scratch/diag/L2_lossmap/perwell_b12_full2.parquet')
D = '/workspace/scratch/dec/'
for f in ['single_e01_0.35', 'single_c03_0.35', 'd10_base_0.35', 'base_0.35']:
    s = pd.read_parquet(D + f + '.parquet').s.reindex(v.index)
    d = v.s - s; w = v.w_test
    mu = (w*d).sum(); sd = np.sqrt((w*(d-mu)**2).sum())
    print(f'{f:18s} mean {s.mean():.4f} | sub15 - it: plain {d.mean()*100:+.2f} test-w {mu*100:+.2f} pts | per-well SD {sd:.4f} | SE over 300 {sd/np.sqrt(300)*100:.2f} pts | pub-vs-priv SE {sd*np.sqrt(1/300+1/700)*100:.2f} pts | corr {np.corrcoef(v.s, s)[0,1]:.3f}')
