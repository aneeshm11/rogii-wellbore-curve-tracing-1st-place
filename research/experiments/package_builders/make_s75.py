"""Reproducibility folder + notebook of the final stroke file of 12-20 (tooling only, not shipped).   python make_s75.py <name>
Starts from repro/s52a1_with_strokes (models, lineage, pipelines, fusions); adds the independent member i02_s201, the per-row confidences of d10t, the
single-copy runs of the repeated-track scans, and code/final (pack_final.py): sidecars -> rankers / selectors -> build."""
import os, sys, json, shutil, subprocess
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__)); REPRO = "/workspace/rogii/repro"; R = "/workspace/rogii/work/runs"; ART = f"{REPRO}/artifacts"; name = sys.argv[1]; dst = f"{REPRO}/{name}"
runs = ["i02_s201"]; TFM = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(f"{REPRO}/s52a1_with_strokes", dst, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__")); code = f"{dst}/code"
sys.path.insert(0, HERE); import pack_gpu
old = {k: json.load(open(f"{code}/configs/{k}.json")) for k in ("lineage", "dumps", "strands")}
pack_gpu.LINEAGE = pack_gpu.LINEAGE + runs; pack_gpu.MEMBERS = pack_gpu.MEMBERS + runs; lin, dumps, strands = pack_gpu.configs(code)
assert lin[:len(old["lineage"])] == old["lineage"] and dumps[:len(old["dumps"])] == old["dumps"] and strands == old["strands"]
print("lineage +", [(x["name"], x["lib"], {k: x["cfg"].get(k) for k in ("init", "steps", "seed", "pseudo")}) for x in lin[len(old["lineage"]):]])
subprocess.check_call([sys.executable, f"{HERE}/pack_final.py", code]); shutil.rmtree(f"{code}/final/__pycache__", ignore_errors=True)

# artifacts: checkpoint and dumps of the new member, confidence sidecars, single-copy dumps
import torch
out = f"{ART}/models/i02_s201/final.pt"
if not os.path.exists(out):
    src = f"{R}/i02_s201/ema_030000.pt"; os.makedirs(os.path.dirname(out), exist_ok=True); s = torch.load(src, map_location="cpu", weights_only=False); torch.save({"ema": s["ema"], "cfg": s["cfg"], "step": s.get("step")}, out + ".part"); os.replace(out + ".part", out)
def art(m, tag, sub=()):
    o = f"{ART}/dumps/{m}/pred_{tag}"; s = f"{R}/{m}/pred_{tag}"
    if os.path.exists(o): return
    assert os.path.exists(f"{s}/DONE"), s
    os.makedirs(o); [os.link(f"{s}/{f}", f"{o}/{f}") for f in os.listdir(s) if f.endswith(".npz") or f == "DONE"]
    for d in sub: os.makedirs(f"{o}/{d}"); [os.link(f"{s}/{d}/{f}", f"{o}/{d}/{f}") for f in os.listdir(f"{s}/{d}") if ".part" not in f]
    print("artifact +", o, len(os.listdir(o)))
for t in ("fvall", "ftest"): art("i02_s201", t)
for t in ("rvall", "rtest"): art("d10t", t, ("rowp",))
for m in TFM: art(m, "fmask")

src = open(f"{HERE}/make_nb.py").read(); src = src[:src.index("for kind, folder, fname in")]; g = {"__name__": "parts"}; argv = sys.argv; sys.argv = ["make_nb.py", REPRO]; exec(compile(src, "make_nb.py", "exec"), g); sys.argv = argv


def rep(text, a, b):
    assert text.count(a) == 1, (a, text.count(a)); return text.replace(a, b)


RUNNER = rep(rep(g["RUNNER"], "def gpu_job(module, cfg, log):", "def gpu_job(module, cfg, log, **env):"), "QCFG=json.dumps(cfg))\n", "QCFG=json.dumps(cfg), **{k: str(v) for k, v in env.items()})\n")
INPUTS = rep(g["INPUTS"], 'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\n', 'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\nI_MODELS = ["i02_s201"]\n')
INPUTS = rep(INPUTS, "for m in S24_MODELS + TF_MODELS:", "for m in S24_MODELS + TF_MODELS + I_MODELS:")
INPUTS = rep(INPUTS, "missing = [p for p in", '''if not RUN_DUMPS:
    for m, tag in [("d10t", "rvall"), ("d10t", "rtest")] + [(m, "fmask") for m in TF_MODELS]:
        link(ART / "dumps" / m / f"pred_{tag}", WORK / "runs" / m / f"pred_{tag}")
missing = [p for p in''')
FUSE = rep(g["FUSE"], 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=RUN_TRAIN)', 'F24, F24_VAL = fuse("s24_fuse5g", S24, val=True)')
STAGE_B = rep(rep(g["STAGE_B"], "train_models(TF_MODELS)", "train_models(TF_MODELS + I_MODELS)"), "dump_models(TF_MODELS)", '''dump_models(TF_MODELS + I_MODELS)
    for tag, kind in (("rvall", "val"), ("rtest", "test")):
        out = WORK / "runs" / "d10t" / f"pred_{tag}"
        if not (out / "DONE").exists():
            gpu_job("libv.v_09c3a32b.infer", {"ckpt": str(MODELS / "d10t" / "final.pt"), "wells": [[w, None, None] for w in well_ids(kind)], "px_budget": 11501568, "cores": 8,
                    "threads": 3, "need_gpu_gb": 30, "keep_p": 0.05, "dump_emb": True, "out_dir": str(out)}, log_of(f"dump_d10t_{tag}"))''')
TF_PIPES = g["TF_PIPES"].rstrip("\n") + '\npipeline("s60s_i02", ["i02_s201"])\n'
FUSE_TF = rep(g["FUSE_TF"], 'F52, _ = fuse("s52a_1_t", S52A1)\n', 'F52, F52_VAL = fuse("s52a_1_t", S52A1, val=True)\n')

REPEATED = r'''
FX, DUP = TMP / "fx", TMP / "dup"
for d in (FX / "l1", FX / "rd", DUP, TMP / "g1res"):
    d.mkdir(parents=True, exist_ok=True)
pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str})[["id", "curves", "zone"]].to_parquet(FX / "l1" / "sol_b12.parquet")
FE = dict(SUB_NDIGITS=1, FAM_SET="all", MIN_PROB=0)
for kind in ("b12", "test"):
    run("final/period.py", kind, log=log_of(f"period_{kind}"))
run("final/make_masked.py", cores=4, log=log_of("single_copy_images"))
sys.path[:0] = [str(CODE / "final"), str(CODE)]
os.environ.update(RG_WORK=str(WORK), RG_TMP=str(TMP), RG_DATA=str(DATA), RG_CODE=str(CODE))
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
    run("final/mask_score.py", md, WORK / "runs" / "merged" / pn / "val", WORK / "s2" / pn / "stage2.txt", log=lg)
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
run("final/gate_table.py", gd / "fusedf.parquet", DUP / "gate_test.parquet", DUP / "fix_test.parquet", 0.5, cores=4, log=log_of("gate"))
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
    z52, z24 = TMP / "fs" / "s52a_1_t", TMP / "fs" / "s24_fuse5g"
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
shards("final/join_tab2.py", ["val", FX / "join_tab", FX / "alt12", FX / "conf"], 3, VE, "join_tab_val")
shards("final/join_tab2.py", ["test", FX / "join_tab_t", FX / "alt12_t", FX / "conf_t"], 3, T1, "join_tab_test")
print(f"row, stretch and join tables: {time.time() - t0:.0f}s")
'''

LEARN = r'''
t0 = time.time()
UNUSED = "q_sd,na_s10,na_s40,q_s40,dash_s,dash_rel,thick_s,thick_rel,contact,pos,col_s40,w_s20,q_min40"
for o in range(3):
    run("final/rk_train2.py", FX / "rk_val", FX / "rk_lab", FX / "rk", o, UNUSED, cores=9, log=log_of(f"rk_train_{o}"), **FE)
    run("final/rk_pred.py", FX / "rk_test", FX / "rk" / f"o{o}", FX / "rk_t" / f"o{o}", cores=9, log=log_of(f"rk_pred_{o}"), **FE)
run("final/th_train.py", FX / "th_val", FX / "th_p", FX / "th_test", FX / "th_p_t", cores=9, log=log_of("th_train"), **FE)
run("final/alt_sel.py", FX / "alt_tab", FX / "alt_acc", FX / "alt_tab_t", FX / "alt_acc_t", cores=9, log=log_of("alt_sel"), **FE)
run("final/join_sel2.py", FX / "join_tab", FX / "join_p", FX / "join_tab_t", FX / "join_p_t", cores=9, log=log_of("join_sel"), **FE)
for nm in ("rk_train_0", "th_train", "alt_sel", "join_sel"):
    print(nm, "|", [l for l in open(log_of(nm)).read().splitlines() if "AUC" in l or "accepted" in l][-1][:200])
print(f"rankers and selectors: {time.time() - t0:.0f}s")
'''

BUILD = r'''
SPEC = {"repfix": True, "altl": {"dir": str(FX / "alt_acc_t"), "pad": 8}, "jl": {"dir": str(FX / "join_p_t"), "thr": 0.4},
        "th": {"feat": str(FX / "th_test"), "p": str(FX / "th_p_t"), "K": 6.5, "top": 0.12},
        "rk": {"feat": str(FX / "rk_test"), "p": [str(FX / "rk_t" / f"o{o}") for o in range(3)], "c0": 0.02, "top": 0.18},
        "kind": "infl", "rows": "sweep", "dend": 16, "xmargin": 16, "a_mode": "aw", "a_max": 16, "auto_K": True, "pick": "widest", "dot_len": 400, "stroke_nd": 0,
        "max_dot": 2000, "K": 6.25, "wgam": 1.0, "dec": {"max_jump": 256.0, "max_gap": 8}}
FINAL = OUT / "{name}"
FINAL.mkdir(parents=True, exist_ok=True)
for p in FINAL.glob("part_*"):
    p.unlink()
t0 = time.time()
BE = dict(TE, ALTDIR=FX / "alt12_t", RF_ONLY=DUP / "wells_test_all.txt", RF_MODE="all", RF_TRIM=30, RF_TRIMSIDE="left", BT_FIX_PRED=FC, BT_FIX_TABLE=DUP / "fix_test.parquet", NPROC=9)
wait(*[start("final/fastbuild.py", json.dumps(SPEC), FINAL, cores=9, log=log_of(f"build_{i}"), **dict(BE, SHARD=f"{i}/3")) for i in range(3)])
print([l for l in open(log_of("build_0")).read().splitlines() if "wells 1000" in l][-1][:260], f"| {time.time() - t0:.0f}s")
'''.replace("{name}", name)

cells = [g["SETUP"].replace("{kind}", "strokes"), RUNNER, INPUTS, g["GPU_STAGES"], g["STAGE_A"], g["PIPES"], g["S24_PIPES"], FUSE, STAGE_B, TF_PIPES, FUSE_TF, REPEATED, SIDES, LEARN, BUILD, g["CHECK"]]
nb = nbformat.v4.new_notebook(); nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
for i, c in enumerate(cells): s = c.strip("\n"); g["check_clean"](s, f"{name} cell {i}"); nb.cells.append(nbformat.v4.new_code_cell(s))
nbformat.write(nb, f"{dst}/rogii_{name}.ipynb")
open(f"{HERE}/launch_{name}.sh", "w").write(f"""#!/usr/bin/env bash
set -uo pipefail
T=/workspace/scratch/repro_run/{name}
mkdir -p $T
cd $T
export RG_DATA=/workspace/rogii/data RG_CODE={dst}/code RG_ART={ART}
export RG_PREP={ART}/prep RG_WORK=$T/work RG_TMP=$T/tmp RG_OUT=$T/out RG_PYTHON=/workspace/env/bin/python
export PYTHONPATH=/workspace/scratch/repro_tools/mask TMPDIR=/workspace/scratch OMP_NUM_THREADS=2
exec /workspace/env/bin/python /workspace/scratch/repro_tools/run_nb.py {dst}/rogii_{name}.ipynb "$@"
""")
print("written", f"{dst}/rogii_{name}.ipynb", len(cells), "cells | launcher", f"{HERE}/launch_{name}.sh")
