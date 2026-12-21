"""L8: robustness of the predicted TEST mean to the feature set (ridge, alpha 50; 10 x 5-fold OOF on b12). Light job."""
import sys
sys.path.insert(0, "/workspace/scratch/diag/L8_testside")
import numpy as np, pandas as pd
import predict_wells as P
sv, st = P.sv, P.st
for d in (sv, st):
    d["scan_unf"] = d.m_scan * d.unf
sets = {"small minus member-spread": [f for f in P.F_SMALL if f != "kstd_mean"],
        "robust core": ["exp_err_pw", "clean_share", "kf_mean", "lcand", "lfam", "unf", "m_bw", "m_pal", "m_rgba"],
        "core + scan x unf": ["exp_err_pw", "clean_share", "kf_mean", "lcand", "lfam", "unf", "m_bw", "m_pal", "m_rgba", "scan_unf"]}
for nm, F in sets.items():
    p = P.oof("ridge_50", F, reps=10); P.rep(nm, p)
    pt = P.fitpred("ridge_50", F, sv.index, st[F].fillna(0).values)
    print(f"   TEST predicted mean {pt.mean():.4f} | by mode " + " ".join(f"{k}:{v:.3f}" for k, v in pd.Series(pt, index=st.index).groupby(st['mode']).mean().items()))
