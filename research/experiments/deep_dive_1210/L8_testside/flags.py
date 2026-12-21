"""L8: test-side failure flags (unlabelled) - how often each fires on b12 and on test (overall and by cell), and what
flagged b12 wells score.  Light job."""
import numpy as np, pandas as pd
OUT = "/workspace/scratch/diag/L8_testside"
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
sv = pd.read_parquet(f"{OUT}/val_wells_pred.parquet"); st = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
t = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet", columns=["id", "ya", "k", "f", "f_raw"])
fill = t[(t.f >= 0.35) & (t.f_raw < 0.35)].groupby("id").size()
st["n_fill"] = fill.reindex(st.index).fillna(0)
FL = {"nothing kept in >= 1 window": lambda d: d.empty_share > 0,
      "< 1.5 kept in-zone curves / window": lambda d: d.kin_pw < 1.5,
      "clean share < 0.5": lambda d: d.clean_share < 0.5,
      "uncertain share > 0.15": lambda d: d.unc_share > 0.15,
      "count deviation > 1 / window": lambda d: d.cnt_dev > 1.0,
      "kept low-quality trace share > 1 %": lambda d: d.lowq_k_sh > 0.01,
      "kept fragmented share > 0.4": lambda d: d.frag_k_sh > 0.4,
      "kept zone-uncertain share > 0.2": lambda d: d.zunc_k_sh > 0.2,
      "no training well of its family": lambda d: d.fam == 0,
      "predicted score < 0.8": lambda d: d.get("pred", d.get("pred_oof")) < 0.8}
rows = []
for nm, fn in FL.items():
    a = fn(sv); b = fn(st)
    rows.append((nm, a.mean(), sv.s[a].mean() if a.any() else np.nan, sv.s[~a].mean(), b.mean(), int(b.sum()),
                 (st[b]["mode"].isin(["bw", "pal", "gray"])).mean() if b.any() else np.nan, (1 - st.pred[b]).sum() / 10.0))
r = pd.DataFrame(rows, columns=["flag", "b12_rate", "b12_s_flagged", "b12_s_rest", "test_rate", "test_n", "test_scan_share", "test_pred_loss_pts"]).set_index("flag")
print(r.round(3).to_string())
print(f"\nfill rule acted on {int((st.n_fill > 0).sum())} test wells ({int(st.n_fill.sum())} windows); by mode: " + str(st[st.n_fill > 0]["mode"].value_counts().to_dict()))
print("\nworst 25 test wells by predicted score:")
print(st.sort_values("pred")[["mode", "W", "fam", "pred", "pred_lo", "pred_hi", "clean_share", "unc_share", "kin_pw", "cand_pw", "empty_share", "cnt_dev", "n_win", "n_fill"]].head(25).round(3).to_string())
