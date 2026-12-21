"""L8: b12 per-well scores re-weighted to the TEST mix of (mode x familiarity) cells, for submission 15's pipeline and
the d10 single pipeline, against their public-board scores. Light job."""
import numpy as np, pandas as pd
OUT = "/workspace/scratch/diag/L8_testside"; D = "/workspace/scratch/dec"
sv = pd.read_parquet(f"{OUT}/wellstats_val.parquet"); st = pd.read_parquet(f"{OUT}/wellstats_test.parquet")
TEST_MODE_P = {"bw": 0.192, "gray": 0.004, "pal": 0.184, "rgb": 0.569, "rgba": 0.051}
for d in (sv, st):
    d["m"] = d["mode"].replace({"gray": "bw"}); d["u"] = np.where(d.fam < 20, "unf", "fam")
    d["fb"] = pd.cut(d.fam, [-1, 4, 19, 99, 10 ** 9], labels=["0-4", "5-19", "20-99", "100+"]).astype(str)
    d["sc"] = np.where(d.m.isin(["bw", "pal"]), "scan", "rgbx")
for tag, board in {"best15_f": 0.9070, "ctrl_s13s_d10_s0": 0.9017}.items():
    s = pd.read_parquet(f"{D}/{tag}_0.35.parquet").s.reindex(sv.index); v = sv.assign(s=s)
    by = v.groupby("m").s.mean(); rew = sum(TEST_MODE_P[k] * by[k] for k in by.index) / sum(TEST_MODE_P[k] for k in by.index)
    out = [f"{tag}: b12 plain {v.s.mean():.4f} | mode-reweighted {rew:.4f}"]
    for cell in (["m", "u"], ["sc", "fb"], ["m", "fb"]):
        cm = v.groupby(cell).s.mean(); nt = st.groupby(cell).size()
        ok = [k for k in nt.index if k in cm.index]; est = (nt[ok] * cm[ok]).sum() / nt[ok].sum()
        out.append(f"cells {'x'.join(cell)} {est:.4f} (test wells covered {nt[ok].sum()})")
    print(" | ".join(out) + f" | board {board:.4f}")
