"""learning curve of the stroke ranker over wells: out-of-fold AUC and hit rate when only a share of the training wells is used.   rk_lc.py <features> <labels> <option>"""
import sys, os, time
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "/x", sys.argv[3]]
src = open("/workspace/scratch/fx/rk_train2.py").read(); exec(src[:src.index('if __name__ == "__main__":')])
USE = [i for i in USE if i < 31 and NAMES[i] != "q_sd"]
if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    P["num_threads"] = 4; t0 = time.time(); files = sorted(f for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(4) as pool: S = pool.map(samp, files, chunksize=4)
    rng = np.random.default_rng(7); fold = rng.permutation(len(files)) % 5; X = np.concatenate([s[0] for s in S]); Y = np.concatenate([s[1] for s in S]); W = np.concatenate([s[2] for s in S]); W = W / W.mean(); idx = np.concatenate([np.full(len(s[1]), i) for i, s in enumerate(S)]); u = np.random.default_rng(3).random(len(files)); F = fold[idx]
    for fr in (.125, .25, .5, 1.0):
        oof = np.zeros(len(Y))
        for f in range(5): tr = (F != f) & (u[idx] < fr); b = lgb.train(P, lgb.Dataset(X[tr], Y[tr], weight=W[tr]), num_boost_round=NR); oof[F == f] = b.predict(X[F == f], num_threads=4)
        hs = " ".join(f"{q:.2f}:{np.average(Y[oof >= np.quantile(oof, q)], weights=W[oof >= np.quantile(oof, q)]):.4f}" for q in (0.0, 0.5, 0.75, 0.9)); print(f"option {O} share {fr}: ~{int(len(files) * .8 * fr)} wells | AUC {roc_auc_score((Y >= 0.5).astype(int), oof, sample_weight=W):.4f} | hit rate of the best rows {hs} | {time.time() - t0:.0f}s", flush=True)
