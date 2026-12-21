#!/usr/bin/env python
"""L6 audit: what share of the training draws went to pseudo-labelled (test / held-out) wells in the self-training
runs, per mode, with the production sampler (data.mode_weights over the combined table, blend 0.7)? Also: how many
crops each well saw. Reads wells tables only; light."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

W = "/workspace/rogii/work"
wells = data.wells_table()
ag = pd.read_parquet(f"{W}/eda/out/e06_agree.parquet").set_index("id").agree
lab = wells[(wells.part != "b12") & ~wells.id.isin(set(ag[ag < 0.5].index))].copy()
lab["src"] = "labelled"
runs = {"d10_cst": "s11_h06_l02", "d11_cst": "s13_h06_l02", "g31_cst": "s14_carve", "c04_st": "s04m_h06_l02"}
for run, ps in runs.items():
    cfg = json.load(open(f"{W}/runs/{run}/cfg.json"))
    pw = pd.read_parquet(f"{W}/pseudo/{ps}/wells.parquet")
    pw = pw[pw.clean_frac >= cfg.get("pseudo_min_clean", 0.5)].copy()
    tt = data.test_table() if hasattr(data, "test_table") else None
    # mode / W of pseudo wells: from the wells table (b12) or the test table
    meta = pd.concat([wells[["id", "mode", "W"]], tt[["id", "mode", "W"]]]) if tt is not None else wells[["id", "mode", "W"]]
    pw = pw.drop(columns=[c for c in ("mode", "W") if c in pw.columns]).merge(meta, on="id", how="left")
    pw["src"] = np.where(pw.id.isin(wells.id), "pseudo_b12", "pseudo_test")
    comb = pd.concat([lab[["id", "mode", "W", "src"]], pw[["id", "mode", "W", "src"]]], ignore_index=True)
    wt = data.mode_weights(comb, cfg.get("blend", 0.7))
    comb["w"] = wt / wt.sum()
    steps = cfg["steps"]
    # crops per step: px_budget / (1024 * width) ~ batch; use the logged mean batch ~ 9-10
    bs = cfg["px_budget"] / (1024 * 1700)
    tot = steps * bs
    sh = comb.groupby("src").w.sum()
    print(f"== {run} ({steps} steps, ~{bs:.1f} crops/step, ~{tot:,.0f} crops): pseudo wells {len(pw)}; share of draws: " +
          ", ".join(f"{k} {v:.1%}" for k, v in sh.items()))
    g = comb.groupby(["src", "mode"]).agg(n=("id", "size"), share=("w", "sum"))
    g["crops_per_well"] = g.share * tot / g.n
    print(g.round(3).to_string())
