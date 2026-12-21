"""L8: how noisy is a 300-well public board for the DIFFERENCE between two pipelines?  Per-well score differences of
pairs of our own pipelines on b12 (official per-well scores in /workspace/scratch/dec/), their SD, and the implied
SD of (a) the public-minus-full-test shift of the difference and (b) the public-minus-private shift.  Light job."""
import numpy as np, pandas as pd
D = "/workspace/scratch/dec"
def L(t):
    return pd.read_parquet(f"{D}/{t}_0.35.parquet").s
pairs = [("best15_f", "ctrl_s13s_d10_s0", "5-model fusion vs its best single member (d10)"),
         ("ctrl_s20s_d10r53f_sA", "ctrl_s20s_d10r53f_sB", "colour-transplant A vs B (same folds)"),
         ("bag_s0", "bag_sbag", "second stage single vs bagged"),
         ("single_c03", "single_c04_st", "c03 vs c04_st (one self-training step)"),
         ("single_c03", "single_c10_long", "c03 vs c10 (24k more steps, other seed)"),
         ("best15_f", "single_c03", "submission-15 pipeline vs early lineage single c03"),
         ("best15_f", "single_e01", "submission-15 pipeline vs independent ConvNeXt-B single (e01)"),
         ("single_c03", "single_e01", "c03 (ConvNeXt-S) vs e01 (ConvNeXt-B), independent trainings")]
print(f"{'pair':70s} {'n':>4s} {'mean diff':>9s} {'sd/well':>8s} {'SD pub-full':>11s} {'SD pub-priv':>11s} {'P(sign flip|true=mean)':>22s}")
from scipy.stats import norm
for a, b, nm in pairs:
    try:
        x = L(a); y = L(b)
    except Exception as e:
        print(nm, "missing", e); continue
    j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna(); d = j.a - j.b
    sd = d.std(); s1 = sd * np.sqrt(1 / 300 - 1 / 1000); s2 = sd * np.sqrt(1 / 300 + 1 / 700)
    print(f"{nm:70s} {len(d):4d} {d.mean():+9.4f} {sd:8.4f} {s1:11.4f} {s2:11.4f} {norm.cdf(-abs(d.mean()) / s2):22.3f}")
# expected maximum of N standard normals (independent) - inflation of a best-of-N public pick, in units of the SD above
rng = np.random.default_rng(0)
for N in (5, 16, 30, 66):
    print(f"E[max of {N:2d} iid N(0,1)] = {rng.standard_normal((20000, N)).max(1).mean():.2f}")
