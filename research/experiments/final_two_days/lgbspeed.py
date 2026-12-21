import os, time, numpy as np, lightgbm as lgb
d = "/workspace/scratch/fx/strip_tab4v"; D = [np.load(f"{d}/{f}") for f in sorted(os.listdir(d))[:400] if f.endswith(".npz")]; X = np.concatenate([q["X"] for q in D]); v = np.nan_to_num(np.concatenate([q["m"] for q in D])[:, 4]); m = v != 0; X, y, w = X[m], (v[m] > 0).astype(int), np.abs(v[m]); print(X.shape, int(y.sum()))
for rep in (1, 4):
    XX, yy, ww = np.tile(X, (rep, 1)), np.tile(y, rep), np.tile(w, rep) / w.mean()
    for t in (1, 2, 4, 8):
        P = dict(objective="binary", learning_rate=0.03, num_leaves=8, min_data_in_leaf=100, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, verbose=-1, num_threads=t, deterministic=True, force_row_wise=True)
        a = time.time(); lgb.train(P, lgb.Dataset(XX, yy, weight=ww), 250); print(len(XX), "rows", t, "threads", round(time.time() - a, 1), "s", flush=True)
