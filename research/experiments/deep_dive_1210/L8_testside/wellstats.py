"""L8: per-well UNLABELLED statistics of submission 15's pipeline (fused score f, member scores p0..p4, candidate features)
for the 415 held-out wells (b12) and the 1,000 test wells.  Labels are never used here (except copied through for b12:
the per-well official score `s` of submission 15, and the label-derived window counts, kept in separate columns that
the predictor must NOT use).

Light job: python wellstats.py  -> wellstats_val.parquet, wellstats_test.parquet (in this directory)."""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
os.environ.setdefault("FAM_SET", "all")
from lib import data
import stage2

OUT = "/workspace/scratch/diag/L8_testside"
S = "/workspace/scratch/diag/shared"
TAU = 0.35
COLS = ["id", "ya", "k", "f", "p0", "p1", "p2", "p3", "p4", "prob", "qual", "msc", "zfrac", "zw_mean", "zl_mean", "zw_out",
        "length", "rows_frac", "jitter", "w_mean", "frac_wide", "n_parts", "ch", "ch_len", "trk", "trk_K", "trk_n", "trk_surplus",
        "c_sat", "n_dup_hi", "maxF_hi", "cl_frac50", "x_mean", "Wimg", "n_cand"]


def well_stats(d, side):
    t0 = time.time()
    d = d.copy()
    P = d[["p0", "p1", "p2", "p3", "p4"]].values.astype(np.float64)
    d["pstd"] = P.std(1)
    d["flip"] = ((P >= TAU).any(1) & (P < TAU).any(1)).astype(float)          # members disagree about keep / drop
    d["kept"] = (d.f >= TAU).astype(float)
    d["unc"] = ((d.f >= 0.2) & (d.f <= 0.6)).astype(float)
    d["inz"] = (d.zfrac >= 0.5).astype(float)                                 # zone head: candidate mostly inside the zone
    d["kin"] = d.kept * d.inz
    d["err_k"] = d.kept * (1 - d.f)                                           # expected spurious mass if f were calibrated
    d["err_d"] = (1 - d.kept) * d.f                                           # expected missed mass among dropped
    d["lowq_k"] = d.kept * (d.qual < 0.8)
    d["lowmsc_k"] = d.kept * (d.msc < 0.5)
    d["zunc_k"] = d.kept * ((d.zfrac > 0.2) & (d.zfrac < 0.8))
    d["frag_k"] = d.kept * (d.n_parts > 1)
    d["iso_k"] = d.kept * (d.ch_len <= 1)
    d["dup_k"] = d.kept * (d.n_dup_hi > 0)
    d["col_k"] = d.kept * (d.c_sat > 0.3)
    d["kf"] = d.kept * d.f
    d["kstd"] = d.kept * d.pstd
    d["kflip"] = d.kept * d.flip
    d["mid_k"] = d.kept * (d.f < 0.6)                                          # kept but below 0.6
    d["near_d"] = (1 - d.kept) * (d.f >= 0.2)                                  # dropped but above 0.2

    # window level
    gw = d.groupby(["id", "ya"])
    win = gw.agg(nc=("f", "size"), nk=("kept", "sum"), nkin=("kin", "sum"), nunc=("unc", "sum"), ek=("err_k", "sum"),
                 ed=("err_d", "sum"), fmax=("f", "max"), zmax=("zfrac", "max"), nflip=("flip", "sum"))
    win["exp_err"] = win.ek + win.ed
    win["empty"] = (win.nk == 0).astype(float)
    win["zlook"] = ((win.zmax >= 0.5) | (win.nk > 0)).astype(float)            # "scored-looking": something zone-like
    win["clean"] = (win.nunc == 0).astype(float)
    # count consistency inside a well: kept count against the well's modal kept count (windows that look scored)
    w2 = win[win.zlook > 0].reset_index()
    modal = w2.groupby("id").nkin.agg(lambda s: s.value_counts().idxmax())
    w2["dev"] = (w2.nkin - w2.id.map(modal)).abs()
    cons = w2.groupby("id").agg(cnt_dev=("dev", "mean"), cnt_off=("dev", lambda s: float((s > 0).mean())),
                                nk_std=("nkin", "std"), nk_mean=("nkin", "mean"), n_zlook=("nkin", "size"))
    ww = win.reset_index().groupby("id").agg(n_win=("ya", "size"), cand_pw=("nc", "mean"), kept_pw=("nk", "mean"), kin_pw=("nkin", "mean"),
                                             empty_share=("empty", "mean"), zlook_share=("zlook", "mean"), clean_share=("clean", "mean"),
                                             exp_err_pw=("exp_err", "mean"), ek_pw=("ek", "mean"), ed_pw=("ed", "mean"),
                                             fmax_mean=("fmax", "mean"), flip_pw=("nflip", "mean"), unc_pw=("nunc", "mean"))
    # candidate level per well
    g = d.groupby("id")
    cand = g.agg(n_cand=("f", "size"), unc_share=("unc", "mean"), pstd_mean=("pstd", "mean"), flip_share=("flip", "mean"),
                 n_kept=("kept", "sum"), f_mean=("f", "mean"), inz_share=("inz", "mean"))
    ks = g[["kept", "kin", "lowq_k", "lowmsc_k", "zunc_k", "frag_k", "iso_k", "dup_k", "col_k", "kf", "kstd", "kflip", "mid_k", "near_d", "err_k", "err_d"]].sum()
    nk = ks.kept.clip(lower=1)
    out = pd.DataFrame(index=cand.index)
    for c in ["lowq_k", "lowmsc_k", "zunc_k", "frag_k", "iso_k", "dup_k", "col_k", "kflip", "mid_k"]:
        out[c + "_sh"] = ks[c] / nk                                             # shares among kept candidates
    out["kf_mean"] = ks.kf / nk; out["kstd_mean"] = ks.kstd / nk; out["kin_sh"] = ks.kin / nk
    out["near_d_pk"] = ks.near_d / nk                                           # dropped-but-plausible per kept curve
    out["err_k_pk"] = ks.err_k / nk; out["err_d_pk"] = ks.err_d / nk
    # length-weighted uncertainty (long candidates matter more for F)
    d["L"] = d.length.clip(lower=1)
    out["unc_share_L"] = (d.unc * d.L).groupby(d.id).sum() / d.L.groupby(d.id).sum()
    out["kept_qual_L"] = (d.kept * d.qual * d.L).groupby(d.id).sum() / (d.kept * d.L).groupby(d.id).sum().clip(lower=1e-9)
    out["kept_jit"] = (d.kept * d.jitter).groupby(d.id).sum() / nk
    out["kept_wmean"] = (d.kept * d.w_mean).groupby(d.id).sum() / nk
    out["kept_zfrac"] = (d.kept * d.zfrac).groupby(d.id).sum() / nk
    out["n_chain_k"] = d[d.kept > 0].groupby("id").ch.nunique().reindex(out.index).fillna(0)
    out["n_trk"] = d[d.trk >= 0].groupby("id").trk.nunique().reindex(out.index).fillna(0)
    out["trk_sur_abs"] = (d.kept * d.trk_surplus.abs()).groupby(d.id).sum() / nk
    st = cand.join(out).join(ww).join(cons)
    st["n_win_total"] = np.nan
    meta = (data.wells_table() if side == "val" else data.test_table()).set_index("id")
    st["W"] = meta.W.reindex(st.index).values; st["H"] = meta.H.reindex(st.index).values; st["mode"] = meta["mode"].reindex(st.index).values
    st["n_win_total"] = np.ceil(st.H / 1600.0)
    st["win_cover"] = st.n_win / st.n_win_total
    fa, fw = stage2.fam_counts(list(st.index)); st["fam"] = [fa[i] for i in st.index]; st["fam_w"] = [fw[i] for i in st.index]
    st["fam_near"] = [stage2.fam_counts.near[i] for i in st.index]
    st["lfam"] = np.log1p(st.fam); st["unf"] = (st.fam < 20).astype(int)
    print(f"{side}: {len(st)} wells, {len(d)} candidates, {time.time() - t0:.0f}s", flush=True)
    return st


if __name__ == "__main__":
    v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=COLS + ["counted", "paired", "bestF", "ng_win"])
    t = pd.read_parquet(f"{S}/best_test_table.parquet", columns=COLS + ["f_raw"])
    t["f_fill"] = t.f; t["f"] = t.f_raw                                          # statistics without the fill rule (b12's f has none)
    sv = well_stats(v, "val"); st = well_stats(t, "test")
    # labels of b12 (NOT predictors): official per-well score, scored windows, annotated curves per scored window
    s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
    sv["s"] = s.reindex(sv.index)
    lw = v[v.ng_win.notna() & (v.ng_win > 0)].groupby(["id", "ya"]).ng_win.first()
    sv["lab_nwin_sc"] = lw.groupby(level=0).size().reindex(sv.index)
    sv["lab_ann_pw"] = lw.groupby(level=0).mean().reindex(sv.index)
    sv["lab_paired_share_k"] = v[(v.f >= TAU) & v.counted].groupby("id").paired.mean().reindex(sv.index)
    sv.to_parquet(f"{OUT}/wellstats_val.parquet"); st.to_parquet(f"{OUT}/wellstats_test.parquet")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)
    num = [c for c in st.columns if c not in ("mode",)]
    cmp_ = pd.DataFrame({"b12_mean": sv[num].mean(), "test_mean": st[num].mean(), "b12_med": sv[num].median(), "test_med": st[num].median()})
    print(cmp_.round(4).to_string())
    print("missing s:", int(sv.s.isna().sum()))
