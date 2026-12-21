import os
W, S = "/workspace/rogii", "/workspace/scratch"; P = [l.split("\t")[0] for l in open(f"{W}/progress/tidy_1220_plan.tsv").read().splitlines()[1:]]; inside = lambda x: any(x == p or x.startswith(p + "/") for p in P); bad = {}; n = 0
for root in (f"{W}/work", f"{W}/repro", f"{W}/subs", S):
    for d, ds, fs in os.walk(root):
        if inside(d): ds[:] = []; continue
        for x in ds + fs:
            q = f"{d}/{x}"
            if os.path.islink(q) and not inside(q):
                n += 1; t = os.path.normpath(os.path.join(d, os.readlink(q))); r = os.path.realpath(q)
                if inside(t) or inside(r): bad.setdefault(d, [0, t]); bad[d][0] += 1
print("links checked", n, "| kept links that would break:", sum(v[0] for v in bad.values()))
for k, v in list(bad.items())[:12]: print("  ", k, v)
