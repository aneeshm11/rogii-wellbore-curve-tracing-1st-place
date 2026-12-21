"""Step 1 of lens L3: do annotators follow a family convention about WHICH curves to trace?
For families (same W x mode; also W x mode x TIFF fingerprint) with >= 3 held-out wells: match every labelled chain of
well A to its nearest labelled chain in every other well B of the family; agreement of the annotation status of
matched chains against chance (Cohen's kappa on the matched pairs; label-permutation base inside B).
Then the decision value: per target chain, the majority label of its matches in ALL other wells of the family versus
the model's own chain decision (how many model mistakes the convention would fix, how many right decisions it would break).
  python l3_agree.py <table.parquet> <score_col> <tag>"""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib

tab, scol, tag = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = "/workspace/scratch/diag/L3_convention/"
t0 = time.time()
t = pd.read_parquet(tab)
c = l3lib.chain_table(t, score_cols=[scol])
nw = t.groupby("id").nw_sc.first()
c["wt"] = c.nl / c.id.map(nw).clip(lower=1)            # share of the well's scored windows the chain is labelled in
fk = l3lib.family_keys(c.id.unique())
c["fam0"] = c.id.map(fk.fam0); c["fam1"] = c.id.map(fk.fam1); c["fam_tr"] = c.id.map(fk.fam_tr)
lab = (c.nl > 0).values
print(f"{tag}: chains {len(c)}, labelled {lab.sum()}, wells {c.id.nunique()} | {time.time() - t0:.0f}s", flush=True)


def kappa(ya, yb, w):
    w = w / w.sum(); po = float((w * (ya == yb)).sum()); p1 = float((w * ya).sum()); p2 = float((w * yb).sum())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return po, pe, (po - pe) / max(1e-9, 1 - pe)


def summarize(pm, thr, by_fam=False):
    m = pm[pm.d <= thr]
    ya = c.y.values[m.ia]; yb = c.y.values[m.ib]; w = c.wt.values[m.ia]
    cov = float(c.wt.values[pm.ia][pm.d.values <= thr].sum() / max(1e-12, c.wt.values[pm.ia].sum()))
    po, pe, k = kappa(ya, yb, w)
    # permutation base inside B: agreement with a random labelled chain of B (unweighted share of annotated chains of B)
    qB = c[lab].groupby("id").y.mean()
    q = m.B.map(qB).values; base = float((w * (ya * q + (1 - ya) * (1 - q))).sum() / w.sum())
    res = dict(thr=thr, n=len(m), cover=cov, agree=po, base_perm=base, pe=pe, kappa=k)
    if by_fam:
        out = []
        for f, g in m.groupby("fam"):
            ya_ = c.y.values[g.ia]; yb_ = c.y.values[g.ib]; w_ = c.wt.values[g.ia]
            po_, pe_, k_ = kappa(ya_, yb_, w_)
            # per family also the unweighted version over substantial chains (nl >= 3)
            s = c.nl.values[g.ia] >= 3
            po_s, pe_s, k_s = kappa(ya_[s], yb_[s], np.ones(s.sum())) if s.sum() > 10 else (np.nan, np.nan, np.nan)
            out.append(dict(fam=f, wells=g.A.nunique(), fam_tr=int(c.loc[g.ia.iloc[0], "fam_tr"]), pairs=len(g), agree=po_, pe=pe_, kappa=k_, agree_sub=po_s, kappa_sub=k_s))
        res["fam"] = pd.DataFrame(out).sort_values("wells", ascending=False)
    return res


rep = []
for famcol in ("fam0", "fam1"):
    fam_wells = c.groupby(famcol).id.unique()
    fam_wells = {f: list(w) for f, w in fam_wells.items() if len(w) >= 3}
    nwells = sum(len(w) for w in fam_wells.values())
    print(f"\n== {famcol}: {len(fam_wells)} families with >= 3 wells, {nwells} wells; unfamiliar (< 20 training wells): "
          f"{sum(1 for f, w in fam_wells.items() if c[c.id == w[0]].fam_tr.iloc[0] < 20)} families", flush=True)
    for sig in l3lib.SIGS:
        pm = l3lib.pair_matches(c, famcol, sig, fam_wells, b_mask=lab)
        pm = pm[lab[pm.ia.values]].reset_index(drop=True)
        for thr in (0.5, 1.0, 1.5, 2.0, 3.0, np.inf):
            r = summarize(pm, thr)
            rep.append(dict(famcol=famcol, sig=sig, **r))
            print(f"  {sig:6s} thr {thr:4.1f} | matched pairs {r['n']:7d} cover {r['cover']:.3f} | agreement {r['agree']:.3f} chance(kappa) {r['pe']:.3f} perm-base {r['base_perm']:.3f} | kappa {r['kappa']:.3f}", flush=True)
        if famcol == "fam0" and sig == "S3all":
            pm.to_parquet(OUT + f"{tag}_pm_{famcol}_{sig}.parquet")
        if sig == "S3all":
            r = summarize(pm, 1.0, by_fam=True)
            pd.set_option("display.width", 220)
            print(r["fam"].round(3).to_string(index=False), flush=True)
            r["fam"].to_csv(OUT + f"{tag}_fam_{famcol}.csv", index=False)

        # decision value: majority label of matches in all other wells (k = all) against the model's chain decision
        if famcol == "fam0":
            for thr in (1.0, 2.0):
                m = pm[pm.d <= thr]
                g = m.assign(yb=c.y.values[m.ib]).groupby("ia").agg(rate_all=("yb", "mean"), n_ref=("yb", "size"))
                tg = c.loc[g.index].copy(); tg["rate_all"] = g.rate_all.values; tg["n_ref"] = g.n_ref.values
                tg = tg[tg.nl > 0]
                dec = (tg[scol + "_dl"] >= 0.5).astype(float)          # model keeps the chain in most labelled windows
                maj = (tg.rate_all >= 0.5).astype(float)
                wrong = dec != tg.y; w_ = tg.wt
                fix = ((maj == tg.y) & wrong); brk = ((maj != tg.y) & ~wrong)
                auc_m = roc_auc_score(tg.y, tg[scol + "_m"], sample_weight=w_); auc_c = roc_auc_score(tg.y, tg.rate_all, sample_weight=w_)
                # does the convention add to the model? logistic fit on both, 5-fold by well (weighted AUC)
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import GroupKFold
                X = np.c_[np.log(np.clip(tg[scol + "_m"], 1e-4, 1 - 1e-4) / (1 - np.clip(tg[scol + "_m"], 1e-4, 1 - 1e-4))), tg.rate_all.values]
                oof = np.zeros(len(tg)); oof1 = np.zeros(len(tg))
                for a, b in GroupKFold(5).split(X, tg.y, tg.id):
                    oof[b] = LogisticRegression(C=1.0).fit(X[a], tg.y.values[a], sample_weight=w_.values[a]).predict_proba(X[b])[:, 1]
                    oof1[b] = LogisticRegression(C=1.0).fit(X[a, :1], tg.y.values[a], sample_weight=w_.values[a]).predict_proba(X[b, :1])[:, 1]
                print(f"  [{sig} thr {thr}] targets {len(tg)} chains (weight {w_.sum():.1f} well-windows) | model-wrong chains {int(wrong.sum())} (w {w_[wrong].sum():.2f}) | "
                      f"majority-of-matches fixes {int(fix.sum())} (w {w_[fix].sum():.2f}) breaks {int(brk.sum())} (w {w_[brk].sum():.2f}) | "
                      f"wAUC model {auc_m:.4f} convention {auc_c:.4f} | logit(model) alone {roc_auc_score(tg.y, oof1, sample_weight=w_):.4f} -> + convention {roc_auc_score(tg.y, oof, sample_weight=w_):.4f}", flush=True)
pd.DataFrame(rep).to_csv(OUT + f"{tag}_agree.csv", index=False)
print(f"done {time.time() - t0:.0f}s")
