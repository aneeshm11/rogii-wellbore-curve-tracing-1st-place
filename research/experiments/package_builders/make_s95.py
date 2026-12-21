"""Reproducibility folder + notebook of the final stroke file of 12-20, method with split track edges, exact-copy scans and the larger stroke budget (tooling only, not shipped).   python make_s95.py <name> [x09] [x06]
12-20 11:00: the keep / drop scores of all members are averaged (log-odds, share SHARE) with ONE pooled model (final/pool.py): the members' views of the b12 wells + x09 / x06 on b12 and on the wells those two never saw; wells with a misplaced annotation are never trained on
env also: SHARE, THK, POOLCFG = json {own, dv, nw, trees, seeds, kw}
env: ART_NAME, SPLIT_CUT, WX, WIDE, KFILE (strokes per curve length), WGAM (well-size exponent), RTOP / RC0 (stroke share and price), WITH_PLAIN=1 (also the stroke-free file)
Starts from repro/s52a1_with_strokes (models, lineage, pipelines, fusions); adds the independent member i02_s201, the per-row confidences of d10t, the
single-copy runs of the repeated-track scans, and code/final (pack_final.py): sidecars -> rankers / selectors -> build."""
import os, sys, json, shutil, subprocess
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__)); REPRO = "/workspace/rogii/repro"; R = "/workspace/rogii/work/runs"; ART = f"{REPRO}/{os.environ.get('ART_NAME', 'artifacts')}"; name = sys.argv[1]; dst = f"{REPRO}/{name}"
XT = [a for a in sys.argv[2:] if a in ("x09", "x06", "x03")]; XM = {"x09": ("x09_s301", "ex_b09_b11", ("b09", "b10", "b11")), "x06": ("x06_s302", "ex_b06_b08", ("b06", "b07", "b08")), "x03": ("x03_s303", "px_b01_b05r", ("b01", "b02", "b03", "b04", "b05"))}; VD = [a for a in XT if a != "x03"]; runs = ["i02_s201"] + [XM[a][0] for a in XT]; TFM = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(f"{REPRO}/s52a1_with_strokes", dst, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__")); code = f"{dst}/code"
sys.path.insert(0, HERE); import pack_gpu
_lib = pack_gpu.lib_of
def lib_same(m, sub):
    """x03 was trained with the library of x06; only guard.py (choice of the CPU cores) had changed"""
    if m != "x03_s303": return _lib(m, sub)
    import filecmp; a_, b_ = f"{R}/x06_s302/src/xlib_x06_s302", f"{R}/x03_s303/src/xlib_x03_s303"; d_ = filecmp.dircmp(a_, b_, ignore=["__pycache__"]); assert d_.diff_files == ["guard.py"] and not d_.left_only and set(d_.right_only) <= {"guard_bak_1051.py"}, (d_.diff_files, d_.left_only, d_.right_only); return _lib("x06_s302", "xlib_x06_s302")
pack_gpu.lib_of = lib_same
_ph = pack_gpu.placeholder
pack_gpu.placeholder = lambda v: "{ART}/extra/" + v.rsplit("/", 1)[1] if isinstance(v, str) and v.startswith("/workspace/scratch/gpu2/ex_b") else _ph(v)
old = {k: json.load(open(f"{code}/configs/{k}.json")) for k in ("lineage", "dumps", "strands")}
pack_gpu.LINEAGE = pack_gpu.LINEAGE + runs; pack_gpu.MEMBERS = pack_gpu.MEMBERS + ["i02_s201"]; lin, dumps, strands = pack_gpu.configs(code)
assert lin[:len(old["lineage"])] == old["lineage"] and dumps[:len(old["dumps"])] == old["dumps"] and strands == old["strands"]
print("lineage +", [(x["name"], x["lib"], {k: x["cfg"].get(k) for k in ("init", "steps", "seed", "pseudo")}) for x in lin[len(old["lineage"]):]])
SHARE = float(os.environ.get("SHARE", "0.75")); POOLCFG = {"lib": "xgb", "own": 0.05, "dv": 0.25, "nw": 1.0, "ww": 0.5, "trees": 800, "seeds": 1, "kw": {}, **json.loads(os.environ.get("POOLCFG", "{}"))}
import pack; _src, _rules = pack.CPU_FILES["tools/stage2.py"]; pack.emit(f"{code}/tools/stage2.py", open(_src).read(), "tools/stage2.py", _rules)
_g = open(f"{code}/lib/guard.py").read(); _a = """        cand = sorted([c for c in full if c not in taken], key=lambda c: (load[c], c)) or sorted(full, key=lambda c: (load[c], c))
        cores = sorted(cand[:n])
"""; assert _g.count(_a) == 1
_g = _g.replace(_a, """        pool = [c for c in full if c not in taken] or full
        cores = []
        for _ in range(min(n, len(pool))):
            side = {c: c ^ 1 if (c ^ 1) < len(load) else c for c in pool}
            cores.append(min((c for c in pool if c not in cores), key=lambda c: (load[c] + 0.7 * load[side[c]] + (60.0 if side[c] in taken or side[c] in cores else 0.0), c)))
        cores = sorted(cores)
"""); _r = 'CORE_REG = f"{SCRATCH}/core_claims"'; assert _g.count(_r) == 1; _g = _g.replace(_r, 'CORE_REG = os.environ.get("RG_CORE_REG") or (' + _r.split("=", 1)[1].strip() + ")"); open(f"{code}/lib/guard.py", "w").write(_g); compile(_g, "guard.py", "exec")
subprocess.check_call([sys.executable, f"{HERE}/pack_final.py", code]); shutil.rmtree(f"{code}/final/__pycache__", ignore_errors=True)

# artifacts: checkpoint and dumps of the new member, confidence sidecars, single-copy dumps
import torch
for m_ in runs:
    out = f"{ART}/models/{m_}/final.pt"
    if os.path.exists(out): continue
    src = sorted(f"{R}/{m_}/{f}" for f in os.listdir(f"{R}/{m_}") if f.startswith("ema_"))[-1]; os.makedirs(os.path.dirname(out), exist_ok=True); s = torch.load(src, map_location="cpu", weights_only=False); torch.save({"ema": s["ema"], "cfg": s["cfg"], "step": s.get("step")}, out + ".part"); os.replace(out + ".part", out)
def art(m, tag, sub=()):
    o = f"{ART}/dumps/{m}/pred_{tag}"; s = f"{R}/{m}/pred_{tag}"
    if os.path.exists(o): return
    assert os.path.exists(f"{s}/DONE"), s
    os.makedirs(o); [os.link(f"{s}/{f}", f"{o}/{f}") for f in os.listdir(s) if f.endswith(".npz") or f == "DONE"]
    for d in sub: os.makedirs(f"{o}/{d}"); [os.link(f"{s}/{d}/{f}", f"{o}/{d}/{f}") for f in os.listdir(f"{s}/{d}") if ".part" not in f]
    print("artifact +", o, len(os.listdir(o)))
for t in ("fvall", "ftest"): art("i02_s201", t)
for t in ("rvall", "rtest"): art("d10t", t, ("rowp",))
for m in TFM:
    art(m, "fmask")
    for f in os.listdir(f"{R}/{m}/pred_fext"):                    # the three scans of the weaker-repetition rule
        if f.endswith(".npz") and not os.path.exists(f"{ART}/dumps/{m}/pred_fmask/{f}"): os.link(f"{R}/{m}/pred_fext/{f}", f"{ART}/dumps/{m}/pred_fmask/{f}")
for m in TFM:                                                    # 12-20: the two scans of the exact-copy rule (one of them replaces a run on a wrongly cut image)
    for tag, w in (("fex2", "989d9497"), ("fex3", "4e50b900")):
        o = f"{ART}/dumps/{m}/pred_fmask/{w}.npz"; s_ = f"{R}/{m}/pred_{tag}/{w}.npz"
        if os.path.exists(o) and not os.path.samefile(o, s_): os.unlink(o)
        if not os.path.exists(o): os.link(s_, o)
for a in VD: art(XM[a][0], "fvall")
for a in XT:
    m_, ex, _p = XM[a]; os.makedirs(f"{ART}/extra", exist_ok=True); [shutil.copy(f"/workspace/scratch/gpu2/{e_}.parquet", f"{ART}/extra/{e_}.parquet") for e_ in (["ex_b01_b05r"] if a == "x03" else [])]; shutil.copy(f"/workspace/scratch/gpu2/{ex}.parquet", f"{ART}/extra/{ex}.parquet"); o = f"{ART}/dumps/{m_}/pred_fx"
    if not os.path.exists(o):
        os.makedirs(o)
        for h in (0, 1, 2):
            for f in (os.listdir(f"{R}/{m_}/pred_fx{h}") if os.path.exists(f"{R}/{m_}/pred_fx{h}/DONE") else []):
                if f.endswith(".npz"): os.link(f"{R}/{m_}/pred_fx{h}/{f}", f"{o}/{f}")
        open(f"{o}/DONE", "w").close(); print("artifact +", o, len(os.listdir(o)))

src = open(f"{HERE}/make_nb.py").read(); src = src[:src.index("for kind, folder, fname in")]; g = {"__name__": "parts"}; argv = sys.argv; sys.argv = ["make_nb.py", REPRO]; exec(compile(src, "make_nb.py", "exec"), g); sys.argv = argv


def rep(text, a, b):
    assert text.count(a) == 1, (a, text.count(a)); return text.replace(a, b)


RUNNER = rep(rep(g["RUNNER"], "def gpu_job(module, cfg, log):", "def gpu_job(module, cfg, log, **env):"), "QCFG=json.dumps(cfg))\n", "QCFG=json.dumps(cfg), **{k: str(v) for k, v in env.items()})\n")
INPUTS = rep(g["INPUTS"], 'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\n', 'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\nI_MODELS = ["i02_s201"]\nUNSEEN = ' + repr({XM[a][0]: (XM[a][1], XM[a][2]) for a in XT}).replace("'", '"') + '\nX_VIEWS = ' + repr([XM[a][0] for a in VD]).replace("'", '"') + '\nX_DUMPS = ' + repr([(XM[a][0], "fx") for a in XT]).replace("'", '"') + '\n')
INPUTS = rep(INPUTS, "for m in S24_MODELS + TF_MODELS:", "for m in S24_MODELS + TF_MODELS + I_MODELS:")
INPUTS = rep(INPUTS, "missing = [p for p in", '''if not RUN_DUMPS:
    for m, tag in [("d10t", "rvall"), ("d10t", "rtest")] + [(m, "fmask") for m in TF_MODELS] + X_DUMPS + [(m, "fvall") for m in X_VIEWS]:
        link(ART / "dumps" / m / f"pred_{tag}", WORK / "runs" / m / f"pred_{tag}")
missing = [p for p in''')
PIPES = g["PIPES"].rstrip("\n") + r"""

def unseen_side(m, tag):
    x = m.split("_")[0]
    md = WORK / "runs" / "merged" / x / "new"
    if not (md / "DONE").exists():
        run("tools/merge_dumps.py", md, json.dumps({"f_min": 0.6, "views": [1]}), WORK / "runs" / m / f"pred_{tag}", log=log_of(f"{x}_merge"), MIN_PROB=0.05)
        (md / "DONE").touch()
    if not (md / "cands.parquet").exists():
        wait(*[start("tools/stage2.py", "tpart", md, i, 3, log=log_of(f"{x}_table_{i}"), MIN_PROB=0, DEC_JSON=OLD_DEC) for i in range(3)])
        run("tools/stage2.py", "tmerge", md, 3, cores=2, log=log_of(f"{x}_table"), MIN_PROB=0, DEC_JSON=OLD_DEC)
    return md


def pooled(members, more, bad, share):
    t0 = time.time()
    out = TMP / "fx" / "pool"
    out.mkdir(parents=True, exist_ok=True)
    names = [m.split("_")[0] for m in more]
    cfg = dict(__POOLCFG__, merged=str(WORK / "runs" / "merged"), members=members, unseen=names, misplaced=str(bad), out=str(out), share=share)
    cfg["donors"] = [[m.split("_")[0], cfg["dv"]] for m in more if m in X_VIEWS]
    (out / "cfg.json").write_text(json.dumps(cfg))
    env = dict(MIN_PROB=0, SUB_NDIGITS=1)
    jobs = [("fold", k) for k in range(5)] + [("all",)]
    for i in range(0, len(jobs), 3):
        wait(*[start("final/pool.py", out / "cfg.json", *j, log=log_of("pool_" + "_".join(map(str, j))), **env) for j in jobs[i:i + 3]])
    if cfg.get("two"):
        run("final/pool.py", out / "cfg.json", "second", cores=8, log=log_of("pool_second"), **env)
    run("final/pool.py", out / "cfg.json", "write", cores=4, log=log_of("pool_write"), **env)
    print(f"pooled keep / drop model: {len(members)} members, further models {names}: {time.time() - t0:.0f}s", flush=True)
    return out / "cfg.json"
""".replace("__POOLCFG__", json.dumps(POOLCFG))
FUSE = rep(g["FUSE"], 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=RUN_TRAIN)', 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=True)')
STAGE_B = rep(rep(g["STAGE_B"], "train_models(TF_MODELS)", "train_models(TF_MODELS + I_MODELS + [m for m, _ in X_DUMPS])"), "dump_models(TF_MODELS)", '''dump_models(TF_MODELS + I_MODELS)
    for tag, kind in (("rvall", "val"), ("rtest", "test")):
        out = WORK / "runs" / "d10t" / f"pred_{tag}"
        if not (out / "DONE").exists():
            gpu_job("libv.v_09c3a32b.infer", {"ckpt": str(MODELS / "d10t" / "final.pt"), "wells": [[w, None, None] for w in well_ids(kind)], "px_budget": 11501568, "cores": 8,
                    "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05, "dump_emb": True, "out_dir": str(out)}, log_of(f"dump_d10t_{tag}"))
    for m, tag in X_DUMPS:
        out = WORK / "runs" / m / f"pred_{tag}"
        if not (out / "DONE").exists():
            gpu_job("libv.v_09c3a32b.infer", {"ckpt": str(MODELS / m / "final.pt"), "wells": [[w, None, None] for w in sorted(pd.read_parquet(ART / "extra" / f"{UNSEEN[m][0]}.parquet").id)],
                    "px_budget": 11501568, "cores": 8, "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05, "out_dir": str(out)}, log_of(f"dump_{m}_{tag}"))
        out = WORK / "runs" / m / "pred_fvall"
        if m in X_VIEWS and not (out / "DONE").exists():
            gpu_job("libv.v_09c3a32b.infer", {"ckpt": str(MODELS / m / "final.pt"), "wells": [[w, None, None] for w in well_ids("val")], "px_budget": 11501568, "cores": 8, "threads": 3,
                    "need_gpu_gb": 30, "keep_p": 0.05, "out_dir": str(out)}, log_of(f"dump_{m}_fvall"))''')
TF_PIPES = g["TF_PIPES"].rstrip("\n") + '\npipeline("s60s_i02", ["i02_s201"])\n' + r"""
MORE_WELLS = {m: unseen_side(m, tag) for m, tag in X_DUMPS}
for m in X_VIEWS:
    side(m.split("_")[0], "val", "fvall", [m])
(TMP / "fx").mkdir(parents=True, exist_ok=True)
MISPLACED = TMP / "fx" / "misplaced.txt"
run("final/inkall.py", ",".join(["b12"] + [p for m in MORE_WELLS for p in UNSEEN[m][1]]), cores=9, log=log_of("misplaced"), SUB_NDIGITS=1, FAM_SET="all", MIN_PROB=0)
k = pd.read_parquet(TMP / "fx" / "inkall.parquet").set_index("id")
k = k[(k.ink - k.ink37 < 0.12) & (k.ink < 0.86)]
MISPLACED.write_text("\n".join(sorted(k.index)) + "\n")
print(f"labelled scans whose annotation does not lie on their ink: {len(k)} (never trained on)")
OWN = {pn: "cands_s2h.parquet" if "r53f" in pn else "cands_s2.parquet" for pn in ("s20s_d10r53f", "s15s_d11", "s15s_d12", "s19s_g31", "s17s_e22", "s28s_d10tr53f", "s52s_d10xr53f", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t")}
POOL = pooled(OWN, list(MORE_WELLS), MISPLACED, __SHARE__)
""".replace("__SHARE__", str(SHARE))
FUSE_TF = rep(g["FUSE_TF"], 'F52, _ = fuse("s52a_1_t", S52A1)\n', 'with_pool = lambda rows: [(n, pn, "cands_s2p.parquet", w) for n, pn, _, w in rows]\nF24, F24_VAL = fuse("s24p", with_pool(S24), val=True)\nF52, F52_VAL = fuse("s52p", with_pool(S52A1), val=True)\n')

REPEATED = r'''
FX, DUP = TMP / "fx", TMP / "dup"
for d in (FX / "l1", FX / "rd", DUP, TMP / "g1res"):
    d.mkdir(parents=True, exist_ok=True)
pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str})[["id", "curves", "zone"]].to_parquet(FX / "l1" / "sol_b12.parquet")
FE = dict(SUB_NDIGITS=1, FAM_SET="all", MIN_PROB=0, RF_REP2=0.7)
for kind in ("b12", "test"):
    run("final/period.py", kind, log=log_of(f"period_{kind}"), RF_REP2=0.7)
run("final/localrep2.py", "test", cores=9, log=log_of("exact_copies"))
run("final/exact_rep.py", "test", DUP / "localp_test.parquet", DUP / "rep_exact_test.json", cores=4, log=log_of("exact_copies"), RF_REP2=0.7)
BASE_ENV.update(RF_REP2="0.7", RF_EXACT=str(DUP / "rep_exact_test.json"))
run("final/make_masked.py", cores=4, log=log_of("single_copy_images"), RF_REP2=0.7)
sys.path[:0] = [str(CODE / "final"), str(CODE)]
os.environ.update(RG_WORK=str(WORK), RG_TMP=str(TMP), RG_DATA=str(DATA), RG_CODE=str(CODE), RF_REP2="0.7", RF_EXACT=str(DUP / "rep_exact_test.json"))
import repfix
REP = repfix.load()
TEST_IDS = pd.read_csv(DATA / "sample_submission.csv", dtype={"id": str}).id.tolist()
FLAGGED = sorted(set(REP) & set(TEST_IDS))
(DUP / "wells_test_all.txt").write_text("\n".join(FLAGGED) + "\n")
if RUN_DUMPS:
    mwork = TMP / "single_copy_work"
    mwork.mkdir(exist_ok=True)
    for p in WORK.iterdir():
        if p.name != "store":
            link(p, mwork / p.name)
    link(DUP / "store", mwork / "store")
    for m in TF_MODELS:
        out = WORK / "runs" / m / "pred_fmask"
        if not (out / "DONE").exists():
            gpu_job("libv.v_09c3a32b.infer", {"ckpt": str(MODELS / m / "final.pt"), "wells": [[w, None, None] for w in sorted(REP)], "px_budget": 4000000, "cores": 4, "threads": 1,
                    "need_gpu_gb": 8, "keep_p": 0.05, "out_dir": str(out)}, log_of(f"dump_{m}_fmask"), RG_WORK=mwork)
ONE_COPY = []
for m, pn in (("d10t", "s28s_d10t"), ("d10x", "s52s_d10x"), ("d11h", "s27s_d11h"), ("d12t", "s28s_d12t"), ("g31t", "s28s_g31t"), ("e22t", "s28s_e22t")):
    md = WORK / "runs" / "merged" / f"{pn}_fmask" / "test"
    lg = log_of(f"single_copy_{m}")
    run("tools/merge_dumps.py", md, json.dumps({"f_min": 0.6, "views": [1]}), WORK / "runs" / m / "pred_fmask", log=lg, MIN_PROB=0.05)
    wait(*[start("tools/stage2.py", "tpart", md, i, 3, log=log_of(f"single_copy_{m}_{i}"), MIN_PROB=0, DEC_JSON=OLD_DEC) for i in range(3)])
    run("tools/stage2.py", "tmerge", md, 3, cores=2, log=lg, MIN_PROB=0, DEC_JSON=OLD_DEC)
    run("final/mask_score.py", md, WORK / "runs" / "merged" / pn / "val", WORK / "s2" / pn / "stage2.txt", log=lg, RF_REP2=0.7)
    run("final/pool.py", POOL, "apply", md, "cands_s2.parquet", cores=4, log=lg, MIN_PROB=0)
    ONE_COPY.append((f"{pn}_fmask", f"{pn}_fmask", "cands_s2.parquet", 2))
zc = TMP / "fs" / "single_copy"
if zc.exists():
    shutil.rmtree(zc)
zc.mkdir(parents=True)
FC = fuse_side("single_copy", ONE_COPY, "test", zc, dict(SUB_NDIGITS=1, FAM_SET="all"))
run("tools/fill_table.py", FC / "fused.parquet", FC / "fusedf.parquet", "f", TAU, 0.05, cores=4, log=log_of("fs_single_copy"), SUB_NDIGITS=1, FAM_SET="all")
gd = DUP / "flagged_test"
gd.mkdir(exist_ok=True)
t = pd.read_parquet(FC / "fusedf.parquet")
t[t.id.isin(FLAGGED)].to_parquet(gd / "fusedf.parquet")
for w in FLAGGED:
    link(FC / f"{w}.npz", gd / f"{w}.npz")
run("final/gate.py", "test", gd, DUP / "gate_test.parquet", cores=6, log=log_of("gate"), **FE)
run("final/gate_table.py", gd / "fusedf.parquet", DUP / "gate_test.parquet", DUP / "fix_test.parquet", 0.5, cores=4, log=log_of("gate"), RF_REP2=0.7)
print(f"repeated-track scans: {len(REP)} ({len(FLAGGED)} in the test set)")
'''

SIDES = r'''
for which, tag in (("val", "val"), ("test", "test")):
    md = WORK / "runs" / "merged" / "s60s_i02" / which
    run("tools/rescore_dump.py", md, md / "cands_s2.parquet", "s2", TMP / "fs" / "i02" / tag, 0.02, log=log_of("rescore_i02"), **FE)
VE = dict(FE, G1_PRED=F24_VAL, G1_TABLE=F24_VAL / "fused.parquet", G1_COL="f", G1_ALT_MODES="rgb,rgba,pal,gray", G1_ALT_PRED=F52_VAL, G1_ALT_TABLE=F52_VAL / "fused.parquet", G1_ALT_COL="f")
TE = dict(FE, G1_PRED=F24_VAL, G1_TABLE=F24_VAL / "fused.parquet", G1_COL="f", BT_PRED=F24, BT_TABLE=F24 / "fusedf.parquet", BT_COL="f", BT_ALT_MODES="rgb,rgba,pal,gray", BT_ALT_PRED=F52,
          BT_ALT_TABLE=F52 / "fusedf.parquet", BT_ALT_COL="f", ALT_SKIP=DUP / "wells_test_all.txt")
T1 = dict(TE, ALT_TEST=1)


def sources(side):
    z52, z24 = TMP / "fs" / "s52p", TMP / "fs" / "s24p"
    return json.dumps([[f"t{i}", str(z52 / f"{side}_{i}")] for i in range(6)] + [["i02", str(TMP / "fs" / "i02" / side)]] + [[f"s{i}", str(z24 / f"{side}_{i}")] for i in range(5)])


def shards(script, args, n, env, tag):
    wait(*[start(script, *args, f"{i}/{n}", cores=9, log=log_of(f"{tag}_{i}"), **env) for i in range(n)])


t0 = time.time()
run("final/alt_side.py", FX / "alt12", sources("val"), log=log_of("alt_side_val"), **VE)
run("final/alt_side.py", FX / "alt12_t", sources("test"), log=log_of("alt_side_test"), **T1)
run("final/conf_side.py", WORK / "runs" / "d10t" / "pred_rvall", FX / "conf", log=log_of("conf_val"), **VE)
run("final/conf_side.py", WORK / "runs" / "d10t" / "pred_rtest", FX / "conf_t", log=log_of("conf_test"), **T1)
run("final/rowdiag.py", FX / "rd", log=log_of("row_labels"), **VE)
CONF_VAL, CONF_TEST = json.dumps([str(FX / "conf")]), json.dumps([str(FX / "conf_t")])
shards("final/rk_feat.py", ["val", FX / "rk_val", FX / "alt12", CONF_VAL], 3, VE, "rk_feat_val")
shards("final/rk_feat.py", ["test", FX / "rk_test", FX / "alt12_t", CONF_TEST], 3, T1, "rk_feat_test")
shards("final/rk_lab.py", [FX / "rk_val", FX / "rk_lab"], 2, VE, "rk_lab")
shards("final/th_feat.py", ["val", FX / "th_val", FX / "alt12", CONF_VAL], 3, VE, "th_feat_val")
shards("final/th_feat.py", ["test", FX / "th_test", FX / "alt12_t", CONF_TEST], 3, T1, "th_feat_test")
shards("final/alt_tab.py", ["val", FX / "alt_tab", FX / "alt12", FX / "conf"], 3, VE, "alt_tab_val")
shards("final/alt_tab.py", ["test", FX / "alt_tab_t", FX / "alt12_t", FX / "conf_t"], 3, T1, "alt_tab_test")
shards("final/alt_tab.py", ["val", FX / "alt_tab0", FX / "alt12", FX / "conf"], 3, dict(VE, ALTK=0), "alt_tab0_val")
shards("final/join_tab2.py", ["val", FX / "join_tab", FX / "alt12", FX / "conf"], 3, VE, "join_tab_val")
shards("final/join_tab2.py", ["test", FX / "join_tab_t", FX / "alt12_t", FX / "conf_t"], 3, T1, "join_tab_test")
shards("final/strip_tab5.py", ["val", FX / "strip_tab"], 3, dict(VE, RD_DIR=FX / "rd"), "strip_tab_val")
shards("final/strip_tab5.py", ["test", FX / "strip_tab_t"], 3, T1, "strip_tab_test")
print(f"row, stretch, join and strip tables: {time.time() - t0:.0f}s")
for m, tag in X_DUMPS[:1]:
    ex, parts = UNSEEN[m]
    x = m.split("_")[0]
    md, xd = MORE_WELLS[m], TMP / "fs" / f"{x}_new"
    run("tools/stage2.py", "apply", md, WORK / "s2" / "s60s_i02" / "stage2.txt", log=log_of(f"{x}_apply"), MIN_PROB=0, DEC_JSON=OLD_DEC)
    run("tools/rescore_dump.py", md, md / "cands_s2.parquet", "s2", xd, 0.02, log=log_of(f"{x}_rescore"), **FE)
    pd.concat([pd.read_csv(DATA / f"train_curves_{p}.csv", dtype={"id": str}) for p in parts])[["id", "curves", "zone"]].to_parquet(FX / f"sol_{x}.parquet")
    run("final/km_from_dump.py", xd, FX / f"km_{x}.parquet", log=log_of(f"{x}_scores"), **FE)
    XE = dict(FE, SOL_PATH=FX / f"sol_{x}.parquet", RD_DIR=FX / f"rd_{x}", G1_PRED=xd, G1_TABLE=FX / f"km_{x}.parquet", G1_COL="f")
    run("final/rowdiag.py", FX / f"rd_{x}", cores=9, log=log_of(f"{x}_row_labels"), **XE)
    shards("final/strip_tab5.py", ["val", FX / f"strip_tab_{x}"], 3, XE, f"strip_tab_{x}")
    print(f"with the unseen wells of {m}: {time.time() - t0:.0f}s")
'''

LEARN = r'''
t0 = time.time()
SPLIT_CUT, WX, WIDE = __CUT__, __WX__, __WIDE__
WELL_LEVEL = "fw_own,fw_kept,fw_same,fw_bey,nw_bey,nw_hi,nw_same,zw_home,zw_strip,zw_bey,zw_in,zw_dz,zw_rel,nwin"
UNUSED = "q_sd,na_s10,na_s40,q_s40,dash_s,dash_rel,thick_s,thick_rel,contact,pos,col_s40,w_s20,q_min40"
for o in range(3):
    run("final/rk_train2.py", FX / "rk_val", FX / "rk_lab", FX / "rk", o, UNUSED, cores=9, log=log_of(f"rk_train_{o}"), **FE)
    run("final/rk_pred.py", FX / "rk_test", FX / "rk" / f"o{o}", FX / "rk_t" / f"o{o}", cores=9, log=log_of(f"rk_pred_{o}"), **FE)
run("final/th_train.py", FX / "th_val", FX / "th_p", FX / "th_test", FX / "th_p_t", cores=9, log=log_of("th_train"), **FE)
run("final/alt_sel.py", FX / "alt_tab", FX / "alt_acc", FX / "alt_tab_t", FX / "alt_acc_t", cores=9, log=log_of("alt_sel"), **FE)
run("final/alt_sel.py", FX / "alt_tab0", FX / "alt_acc0", FX / "alt_tab_t", FX / "alt_acc0_t", cores=9, log=log_of("alt_sel0"), **FE)
run("final/join_sel2.py", FX / "join_tab", FX / "join_p", FX / "join_tab_t", FX / "join_p_t", cores=9, log=log_of("join_sel"), **FE)
SX = dict(EXTRA=",".join(str(FX / f"strip_tab_{m.split('_')[0]}") for m, _ in X_DUMPS[:1]), WEXTRA=WX) if X_DUMPS else {}
run("final/strip_sel7.py", FX / "strip_tab", FX / "split_p", FX / "strip_tab_t", FX / "split_p_t", cores=4, log=log_of("split_sel"), SCUT=SPLIT_CUT, NEGW=0.4, STDONLY=int(not WIDE), DROPC=WELL_LEVEL, **SX, **FE)
run("final/strip_sel7.py", FX / "strip_tab", FX / "strip_p", FX / "strip_tab_t", FX / "strip_p_t", cores=4, log=log_of("strip_sel"), SCUT=0.25, STDONLY=1, DROPC=WELL_LEVEL, **SX, **FE)
for nm in ("rk_train_0", "th_train", "alt_sel", "join_sel", "split_sel", "strip_sel"):
    print(nm, "|", [l for l in open(log_of(nm)).read().splitlines() if "AUC" in l or "accepted" in l or "left out (" in l][-1][:200])
print(f"rankers and selectors: {time.time() - t0:.0f}s")
'''

BUILD = r'''
STRIP = {"dir": str(FX / "strip_p_t"), "thr": 0.25}
SPLIT = {"dir": str(FX / "split_p_t"), "thr": SPLIT_CUT, "mode": "comb", "m": 6, "lim": 46, "rep": 1, "rep_pad": 28}
SHAPE = {"kind": "infl", "rows": "sweep", "dend": 16, "xmargin": 16, "a_mode": "aw", "a_max": 16, "auto_K": True, "pick": "widest", "dot_len": 400, "stroke_nd": 0, "max_dot": 2000, "wgam": __WGAM__,
         "dec": {"max_jump": 256.0, "max_gap": 8}}
SPECS = {"{name}": {"repfix": True, "strip": SPLIT, "altl": {"dir": str(FX / "alt_acc_t"), "pad": 8}, "jl": {"dir": str(FX / "join_p_t"), "thr": 0.4},
                    "th": {"feat": str(FX / "th_test"), "p": str(FX / "th_p_t"), "K": __THK__, "top": 0.12},
                    "rk": {"feat": str(FX / "rk_test"), "p": [str(FX / "rk_t" / f"o{o}") for o in range(3)], "c0": __RC0__, "top": __RTOP__}, **SHAPE, "K": __KFILE__},
         "{name}_nostroke": {"repfix": True, "strip": STRIP, "flip": {"r": 0.4}, "altl": {"dir": str(FX / "alt_acc0_t"), "pad": 8}, "jl": {"dir": str(FX / "join_p_t"), "thr": 0.5}, **SHAPE, "K": 0}}
BE = dict(TE, ALTDIR=FX / "alt12_t", RF_ONLY=DUP / "wells_test_all.txt", RF_MODE="all", RF_TRIM=0, RF_TRIMSIDE="left", BT_FIX_PRED=FC, BT_FIX_TABLE=DUP / "fix_test.parquet", NPROC=9)
for nm, spec in SPECS.items():
    FINAL = OUT / nm
    FINAL.mkdir(parents=True, exist_ok=True)
    for p in FINAL.glob("part_*"):
        p.unlink()
    t0 = time.time()
    wait(*[start("final/fastbuild.py", json.dumps(spec), FINAL, cores=9, log=log_of(f"build_{nm}_{i}"), **dict(BE, SHARD=f"{i}/3")) for i in range(3)])
    done = [l for i in range(3) for l in open(log_of(f"build_{nm}_{i}")).read().splitlines() if "wells 1000" in l]
    print(nm, "|", done[-1][:260], f"| {time.time() - t0:.0f}s")
'''.replace("{name}", name).replace('__WGAM__', os.environ.get('WGAM', '0.5')).replace('__KFILE__', os.environ.get('KFILE', '8.5')).replace('__RC0__', os.environ.get('RC0', '0.02')).replace('__RTOP__', os.environ.get('RTOP', '0.18')).replace('__THK__', os.environ.get('THK', '6.5'))
if not os.environ.get('WITH_PLAIN'):
    i_ = BUILD.index(',\n         "' + name + '_nostroke"'); j_ = BUILD.index('"K": 0}}', i_); BUILD = BUILD[:i_] + '}' + BUILD[j_ + len('"K": 0}}'):]; BUILD = BUILD.replace('STRIP = {"dir": str(FX / "strip_p_t"), "thr": 0.25}\n', '')
LEARN = LEARN.replace("__CUT__", os.environ.get("SPLIT_CUT", "0.15")).replace("__WX__", os.environ.get("WX", "1")).replace("__WIDE__", os.environ.get("WIDE", "False"))

CHECK = g["CHECK"].strip("\n"); a_, b_ = 'zpath = FINAL / "submission.csv.zip"\n', "seen, n_curves, n_pts = [], [], []\n"; assert CHECK.startswith(a_) and CHECK.count(b_) == 1
h_, t_ = CHECK[len(a_):].split(b_); CHECK = h_ + "for nm in SPECS:\n    zpath = OUT / nm / \"submission.csv.zip\"\n" + "\n".join("    " + l if l else l for l in (b_ + t_).split("\n"))
SETUP = g["SETUP"].replace("{kind}", "strokes")
cells = [SETUP, RUNNER, INPUTS, g["GPU_STAGES"], g["STAGE_A"], PIPES, g["S24_PIPES"], FUSE, STAGE_B, TF_PIPES, FUSE_TF, REPEATED, SIDES, LEARN, BUILD, CHECK]
nb = nbformat.v4.new_notebook(); nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
for i, c in enumerate(cells): s = c.strip("\n"); g["check_clean"](s, f"{name} cell {i}"); nb.cells.append(nbformat.v4.new_code_cell(s))
nbformat.write(nb, f"{dst}/rogii_{name}.ipynb")
info = dict(pub_main="-", pub_plain="-", md5_main="-", md5_plain="-", res_main="-", res_plain="-", hours="5"); p_ = f"{HERE}/readme_{name}.json"
if os.path.exists(p_): info.update(json.load(open(p_)))
info.update(name=name, x09_line=" (trained on b12 and on the 1,499 wells that x09_s301 never saw)" if XT else "", extra_dir=", `extra/`" if XT else "", x09_dump=f" and the extra models {', '.join(XM[a][0] for a in XT)} on the wells they never saw" if XT else "")
open(f"{dst}/README.md", "w").write(open(f"{HERE}/readme_s95.tmpl").read().format(**{"train_check": "", **info, "share": f"{round(100 * SHARE)} %", "rest": f"{round(100 - 100 * SHARE)} %", "n_sib": {1: "one", 2: "two", 3: "three"}[len(XT)], "sib": ", ".join(f"{XM[a][0]} without {XM[a][2][0]}-{XM[a][2][-1]}" if a != "x03" else "x03_s303 without 900 wells of b01-b05: all 1-bit, palette and gray scans, rare layouts and a random rest" for a in XT), "n_wells": f"{sum({chr(120) + chr(48) + chr(57): 1499, chr(120) + chr(48) + chr(54): 1499, chr(120) + chr(48) + chr(51): 568}[a] for a in XT):,}"}))
open(f"{HERE}/launch_{name}.sh", "w").write(f"""#!/usr/bin/env bash
set -uo pipefail
T=/workspace/scratch/repro_run/{name}
mkdir -p $T
cd $T
export RG_DATA=/workspace/rogii/data RG_CODE={dst}/code RG_ART={ART}
export RG_PREP={ART}/prep RG_WORK=$T/work RG_TMP=$T/tmp RG_OUT=$T/out RG_PYTHON=/workspace/env/bin/python
export RG_CORE_REG=/workspace/scratch/core_claims PYTHONPATH=/workspace/scratch/repro_tools/mask TMPDIR=/workspace/scratch OMP_NUM_THREADS=2
exec /workspace/env/bin/python /workspace/scratch/repro_tools/run_nb.py {dst}/rogii_{name}.ipynb "$@"
""")
print("written", f"{dst}/rogii_{name}.ipynb", len(cells), "cells | launcher", f"{HERE}/launch_{name}.sh")
