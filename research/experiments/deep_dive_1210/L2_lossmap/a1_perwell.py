"""L2 lens, item 2: per-well loss of submission 15 on b12 decomposed by mode / familiarity / width / length / zero wells,
and per window by number of annotated curves and position (first / last / interior). Exact loss split (geo / miss / spur)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
v, t, win = tables()
print(f"b12 wells {len(v)} | mean s {v.s.mean():.5f} | mode-reweighted {reweight_mode(v.s, v['mode']):.5f}")
# exact per-well split of the loss: well loss = mean over windows of (l_geo + l_miss + l_spur)
pw = win.groupby("id")[["l_geo", "l_miss", "l_spur"]].mean()
v = v.join(pw)
assert np.allclose(v.loss, v.l_geo + v.l_miss + v.l_spur, atol=2e-4), np.abs(v.loss - (v.l_geo + v.l_miss + v.l_spur)).max()
N = len(v)


def table(key, df=v):
    g = df.groupby(key, observed=True)
    o = pd.DataFrame({"wells": g.size(), "mean_s": g.s.mean(), "loss_pts_total": g.loss.sum() / N * 100,
                      "geo_pts": g.l_geo.sum() / N * 100, "miss_pts": g.l_miss.sum() / N * 100, "spur_pts": g.l_spur.sum() / N * 100,
                      "zero_wells": g.s.apply(lambda x: int((x < 1e-9).sum())), "s<0.5": g.s.apply(lambda x: int((x < 0.5).sum()))})
    o["share_of_loss"] = o.loss_pts_total / o.loss_pts_total.sum()
    return o


print("\n== by mode (plain-average points: loss_pts_total sums to 100*(1-mean)) ==")
print(table("mode").round(4).to_string())
print("\n== by familiarity bin (b01-b11 wells with same (W, mode)) ==")
print(table("fam").round(4).to_string())
print("\n== by mode x familiarity ==")
print(table(["mode", "fam"]).round(4).to_string())
print("\n== by width class ==")
print(table("wid").round(4).to_string())
v["len_bin"] = pd.cut(v.nwin, [0, 5, 10, 20, 40, 80, 10**6], labels=["1-5", "6-10", "11-20", "21-40", "41-80", "81+"])
print("\n== by well length (scored windows) ==")
print(table("len_bin").round(4).to_string())
print("\n== zero-score / very low wells ==")
z = v[v.s < 0.5].sort_values("s")
print(z[["mode", "W", "H", "fam_n", "nwin", "n_curves", "s", "l_geo", "l_miss", "l_spur"]].round(3).to_string())
print(f"wells with s == 0: {int((v.s < 1e-9).sum())}, loss pts {v.loss[v.s < 1e-9].sum() / N * 100:.3f}; s < 0.5: {len(z)}, loss pts {z.loss.sum() / N * 100:.3f}")
v.to_parquet(f"{OUT}/perwell_b12.parquet")

# ---- per window ----
win = win.merge(v[["mode", "fam"]], left_on="id", right_index=True)
win["w_well"] = 1.0 / win.nwin / N                       # contribution weight of a window to the plain mean
win["loss"] = 1 - win.score
win["ng_bin"] = pd.cut(win.n_g, [0, 1, 2, 3, 5, 9, 10**6], labels=["1", "2", "3", "4-5", "6-9", "10+"])
win["pos"] = np.where(win.nwin == 1, "only", np.where(win.iw == 0, "first", np.where(win.iw == win.nwin - 1, "last", "interior")))


def wtable(key):
    g = win.groupby(key, observed=True)
    o = pd.DataFrame({"windows": g.size(), "weight_share": g.w_well.sum() * 1.0, "mean_S": g.score.mean(),
                      "loss_pts": g.apply(lambda x: (x.w_well * x.loss).sum() * 100), "geo_pts": g.apply(lambda x: (x.w_well * x.l_geo).sum() * 100),
                      "miss_pts": g.apply(lambda x: (x.w_well * x.l_miss).sum() * 100), "spur_pts": g.apply(lambda x: (x.w_well * x.l_spur).sum() * 100)})
    o["loss_per_weight"] = o.loss_pts / o.weight_share / 100
    return o


print("\n== per window: number of annotated curves (plain points) ==")
print(wtable("ng_bin").round(4).to_string())
print("\n== per window: position in the well ==")
print(wtable("pos").round(4).to_string())
print("\n== per window: n_g bin x mode ==")
print(wtable(["mode", "ng_bin"]).round(4).to_string())
win.to_parquet(f"{OUT}/win_f_annot.parquet")
