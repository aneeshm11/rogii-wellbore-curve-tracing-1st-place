"""Provenance of a fusion (12-14, reproducibility handover): for every member of a member file (pkg/mf_*.txt) -> its merged pipeline
dir -> the run(s) behind it -> each run's cfg.json init chain (recursively) and pseudo-label set. Prints a tree and writes
progress/repro/<mf name>.json.   python provenance.py <mf file> [<mf file> ...]"""
import sys, os, json, re
R = "/workspace/rogii/work/runs"
OUT = "/workspace/rogii/progress/repro"
os.makedirs(OUT, exist_ok=True)


def run_chain(run, seen=None):
    seen = seen or set()
    out = []
    while run and run not in seen:
        seen.add(run)
        cfgp = f"{R}/{run}/cfg.json"
        if not os.path.exists(cfgp):
            out.append(dict(run=run, cfg=None)); break
        c = json.load(open(cfgp))
        init = c.get("init") or c.get("resume") or ""
        nxt = os.path.basename(os.path.dirname(init)) if init else None
        out.append(dict(run=run, steps=c.get("steps"), lr=c.get("lr"), seed=c.get("seed"), pseudo=os.path.basename(str(c.get("pseudo") or "")) or None,
                        boost_part=c.get("boost_part"), init=init or None, has_final=os.path.exists(f"{R}/{run}/final.pt")))
        run = nxt
    return out


def pipeline_runs(pipe):
    """Runs behind a merged pipeline dir: from its log or name (s28s_d10t -> d10t; s28s_d10tr53f -> d10tr53f_cst + d10t + r53/r51)."""
    m = re.match(r"s\d+s_(.+)$", pipe)
    base = m.group(1) if m else pipe
    runs = []
    if base.endswith("r53f"):
        runs = [base + "_cst", base[:-4], "r53_ribc", "r51_rib"]
    else:
        runs = [base]
    runs = [r if os.path.isdir(f"{R}/{r}") else r + "_cst" for r in runs]
    return [r for r in runs if os.path.isdir(f"{R}/{r}")]


for mf in sys.argv[1:]:
    rows = [l.strip().split("|") for l in open(mf) if l.strip() and not l.startswith("#")]
    tree = []
    print(f"== {os.path.basename(mf)}: {len(rows)} members")
    for r in rows:
        name, val_dir, weight = r[0], r[1], r[-1]
        pipe = os.path.basename(os.path.dirname(val_dir))
        item = dict(member=name, weight=weight, pipeline=pipe, runs={})
        for run in pipeline_runs(pipe):
            item["runs"][run] = run_chain(run)
        tree.append(item)
        chains = " | ".join(" <- ".join(f"{x['run']}({x.get('steps')}st,{x.get('pseudo') or 'labelled'})" for x in ch) for ch in item["runs"].values())
        print(f"  {name} (w {weight}) [{pipe}]: {chains[:400]}")
    json.dump(tree, open(f"{OUT}/{os.path.basename(mf).replace('.txt', '')}.json", "w"), indent=1)
