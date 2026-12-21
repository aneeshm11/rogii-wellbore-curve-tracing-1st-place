import json
b = dict(kind="infl", rows="sweep", dend=16, xmargin=16, a_mode="aw", a_max=16, auto_K=True, pick="widest", dot_len=400, stroke_nd=0, max_dot=2000, wgam=1.0, dec=dict(max_jump=256.0, max_gap=8), tag="x", strip=dict(dir="/workspace/scratch/fx/strip_n0.4", thr=.15, mode="comb", m=6, lim=46))
o = {}
for nm, K, rep, split in (("plain", 0, 0, 0), ("fix", 0, 1, 0), ("fix split", 0, 1, 1), ("fix K", 6.5, 1, 0), ("fix split K", 6.5, 1, 1)):
    s = json.loads(json.dumps(b)); s["K"] = K
    if rep: s["repfix"] = True
    if split: s["strip"]["rep"] = 1
    o[nm] = s
print(json.dumps(o))
