"""Writes the two reproducibility notebooks (tooling only, not shipped). Cells hold code only, without comments.
  python make_nb.py <repro_root>
"""
import os, sys, json, ast, io, tokenize
import nbformat

ROOT = sys.argv[1]

SETUP = r'''
import os, sys, json, time, shutil, subprocess, zipfile, hashlib, io, csv, tempfile, importlib.util
from pathlib import Path
import pandas as pd

DATA = Path(os.environ.get("RG_DATA", "/kaggle/input/rogii-wellbore-test"))
CODE = Path(os.environ.get("RG_CODE", "/kaggle/input/rogii-curve-code-{kind}/code"))
ART = Path(os.environ.get("RG_ART", "/kaggle/input/rogii-curve-artifacts"))
PREP = Path(os.environ.get("RG_PREP", "/kaggle/working/prep"))
WORK = Path(os.environ.get("RG_WORK", "/kaggle/working/work"))
TMP = Path(os.environ.get("RG_TMP", "/kaggle/working/tmp"))
OUT = Path(os.environ.get("RG_OUT", "/kaggle/working/out"))
PY = os.environ.get("RG_PYTHON", sys.executable)
for d in (WORK, TMP, OUT, WORK / "logs", WORK / "runs" / "merged", WORK / "s2"):
    d.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)
print(sys.version.split()[0], "|", DATA, "|", CODE, "|", WORK)
'''

RUNNER = r'''
RAM_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
if RAM_GB > 400:
    LIMITS = {"RG_MAX_CORES": "10", "RG_MAX_RSS_GB": "50", "RG_RESERVE_GB": "150"}
else:
    LIMITS = {"RG_MAX_CORES": str(os.cpu_count()), "RG_MAX_RSS_GB": str(int(RAM_GB * 0.8)), "RG_RESERVE_GB": "1"}
PYPATH = os.pathsep.join([str(CODE)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
BASE_ENV = {**os.environ, "RG_CODE": str(CODE), "RG_DATA": str(DATA), "RG_WORK": str(WORK), "RG_TMP": str(TMP),
            "RG_OUT": str(OUT), "PYTHONPATH": PYPATH, "TMPDIR": str(TMP), "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "", **LIMITS}
for k in ("DEC_JSON", "MIN_PROB", "SUB_NDIGITS", "FAM_SET", "FUSE_WRITE", "S2_PARAMS"):
    BASE_ENV.pop(k, None)
BOOT = ("import os, sys, runpy\n"
        "sys.argv = ['job'] + [a for a in os.environ.get('QARGS', '').split('\\x1f') if a]\n"
        "from lib import guard\n"
        "guard.limit_cpu(int(os.environ['QN_CORES']))\n"
        "runpy.run_path(os.environ['QS'], run_name='__main__')")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def start(script, *args, cores=8, log=None, **env):
    n = str(min(int(cores), int(LIMITS["RG_MAX_CORES"])))
    e = dict(BASE_ENV)
    e.update({k: n for k in THREAD_VARS})
    e.update(QS=str(CODE / script), QN_CORES=n, QARGS="".join(f"{a}\x1f" for a in args))
    e.update({k: str(v) for k, v in env.items()})
    fh = open(log, "a") if log else subprocess.DEVNULL
    p = subprocess.Popen([PY, "-c", BOOT], env=e, stdout=fh, stderr=subprocess.STDOUT, cwd=str(WORK))
    p.info = (script, args, log)
    p.fh = fh
    return p


def wait(*procs):
    for p in procs:
        code = p.wait()
        if p.fh is not subprocess.DEVNULL:
            p.fh.close()
        if code != 0:
            tail = open(p.info[2]).read()[-3000:] if p.info[2] else ""
            raise RuntimeError(f"{p.info[0]} {p.info[1]} failed ({p.returncode})\n{tail}")


def run(script, *args, **kw):
    wait(start(script, *args, **kw))


def link(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(Path(src).resolve(), target_is_directory=Path(src).is_dir())


def log_of(name):
    return str(WORK / "logs" / f"{name}.log")


def csv_md5(zpath):
    h = hashlib.md5()
    with zipfile.ZipFile(zpath) as z, z.open(z.namelist()[0]) as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()
'''

INPUTS = r'''
S24_MODELS = ["d10_cst", "d11_cst", "d12_cst", "g31_cst", "e22_cst"]
TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
for name in ("store", "ann", "eda"):
    link(PREP / name, WORK / name)
for m in S24_MODELS + TF_MODELS:
    for tag in ("fvall", "ftest"):
        link(ART / "dumps" / m / f"pred_{tag}", WORK / "runs" / m / f"pred_{tag}")
BUNDLE = ART / "bundle"
missing = [p for p in [WORK / "store", WORK / "ann" / "wells.parquet", WORK / "ann" / "test_wells.parquet", BUNDLE / "regions_val_d10.parquet",
                       BUNDLE / "regions_test_d10.parquet", DATA / "metric.py", DATA / "sample_submission.csv"] if not Path(p).exists()]
print("inputs ok" if not missing else f"missing: {missing}")
assert not missing
'''

PIPES = r'''
P2 = json.dumps({"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60})
OLD_DEC = json.dumps({"wide": 4.0, "sx": 0, "sy": 0})


def side(pn, which, tag, models):
    m_dir = WORK / "runs" / "merged" / pn / which
    if not (m_dir / "DONE").exists():
        dumps = [WORK / "runs" / m / f"pred_{tag}" for m in models]
        views = json.dumps({"f_min": 0.6, "views": [1] * len(models)})
        run("tools/merge_dumps.py", m_dir, views, *dumps, log=log_of(f"pg_{pn}_m{which}"), MIN_PROB=0.05)
        (m_dir / "DONE").touch()
    if not (m_dir / "cands.parquet").exists():
        parts = [start("tools/stage2.py", "tpart", m_dir, i, 3, log=log_of(f"pg_{pn}_t{which}_p{i}"), MIN_PROB=0, DEC_JSON=OLD_DEC) for i in range(3)]
        wait(*parts)
        run("tools/stage2.py", "tmerge", m_dir, 3, cores=2, log=log_of(f"pg_{pn}_t{which}"), MIN_PROB=0, DEC_JSON=OLD_DEC)
    return m_dir


def pipeline(pn, models):
    t0 = time.time()
    val = side(pn, "val", "fvall", models)
    cv = start("tools/stage2.py", "cv", val, 5, log=log_of(f"pg_{pn}_cv"), MIN_PROB=0, SUB_NDIGITS=1, S2_PARAMS=P2)
    test = side(pn, "test", "ftest", models)
    model_file = WORK / "s2" / pn / "stage2.txt"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    run("tools/stage2.py", "fit", val, model_file, "-", P2, log=log_of(f"pg_{pn}_fit"), MIN_PROB=0)
    run("tools/stage2.py", "apply", test, model_file, log=log_of(f"pg_{pn}_fit"), MIN_PROB=0, DEC_JSON=OLD_DEC)
    wait(cv)
    best = [l for l in open(log_of(f"pg_{pn}_cv")).read().splitlines() if l.startswith("BEST")]
    print(f"{pn}: {models} | {time.time() - t0:.0f}s | held-out {best[-1][:120] if best else '-'}", flush=True)


def transplant(model, out_model):
    env = dict(TRANSPLANT=1, TR_MODES="rgb,rgba", C_NEW=2.0, U_PC=0.3, SUB_MODES="rgb,rgba,pal", FAM_SET="all", MIN_PROB=0)
    for which, tag, col, unf in (("val", "fvall", "r53_val_col", "r51_val"), ("test", "ftest", "r53_test_col", "r51_test")):
        out = WORK / "runs" / out_model / f"pred_{tag}"
        if not (out / "DONE").exists():
            run("bundle/rib_dump.py", WORK / "runs" / model / f"pred_{tag}", BUNDLE / f"regions_{which}_d10.parquet", BUNDLE / col, out,
                BUNDLE / unf, log=log_of(f"ribc_dump_{out_model}_{which}"), **env)
            (out / "DONE").touch()
    print(out_model, open(log_of(f"ribc_dump_{out_model}_test")).read().strip().splitlines()[-1][:200], flush=True)


def hybrid(pn, run_name, base_pn):
    run("bundle/mk_hybrid.py", pn, run_name, base_pn, cores=2, log=log_of(f"hybrid_{pn}"))
    print(open(log_of(f"hybrid_{pn}")).read().strip().splitlines()[-1][:160], flush=True)
'''

S24_PIPES = r'''
pipeline("s13s_d10", ["d10_cst"])
transplant("d10_cst", "d10r53f_cst")
pipeline("s20s_d10r53f", ["d10r53f_cst"])
hybrid("s20s_d10r53f", "d10r53f_cst", "s13s_d10")
for pn, m in (("s15s_d11", "d11_cst"), ("s15s_d12", "d12_cst"), ("s19s_g31", "g31_cst"), ("s17s_e22", "e22_cst")):
    pipeline(pn, [m])
'''

TF_PIPES = r'''
for pn, m in (("s28s_d10t", "d10t"), ("s52s_d10x", "d10x"), ("s27s_d11h", "d11h"), ("s28s_d12t", "d12t"), ("s28s_g31t", "g31t"), ("s28s_e22t", "e22t")):
    pipeline(pn, [m])
for m, base_pn, pn in (("d10t", "s28s_d10t", "s28s_d10tr53f"), ("d10x", "s52s_d10x", "s52s_d10xr53f")):
    transplant(m, f"{m}r53f_cst")
    pipeline(pn, [f"{m}r53f_cst"])
    hybrid(pn, f"{m}r53f_cst", base_pn)
'''

FUSE = r'''
TAU = 0.35


def fuse(name, members):
    t0 = time.time()
    z = TMP / "fs" / name
    if z.exists():
        shutil.rmtree(z)
    z.mkdir(parents=True)
    env = dict(SUB_NDIGITS=1, FAM_SET="all")
    dumps = []
    for i0 in range(0, len(members), 3):
        procs = []
        for i, (_, pn, table, _) in enumerate(members[i0:i0 + 3], i0):
            d = WORK / "runs" / "merged" / pn / "test"
            procs.append(start("tools/rescore_dump.py", d, d / table, "s2", z / f"test_{i}", 0.02, log=log_of(f"fs_{name}"), MIN_PROB=0, **env))
            dumps.append(z / f"test_{i}")
        wait(*procs)
    views = json.dumps({"f_min": 0.6, "views": [1] * len(members), "rep": "first"})
    run("tools/merge_dumps.py", z / "mtest" / "d", views, *dumps, log=log_of(f"fs_{name}"), **env)
    weights = json.dumps({"fused": [w for *_, w in members]})
    run("tools/fuse_eval.py", z / "mtest" / "d", weights, log=log_of(f"fs_{name}"), FUSE_WRITE=1, **env)
    run("tools/fill_table.py", z / "mtest" / "d" / "fused.parquet", z / "mtest" / "d" / "fusedf.parquet", "f", TAU, 0.05, cores=4, log=log_of(f"fs_{name}"), **env)
    out = OUT / name / "submission.csv.zip"
    run("tools/make_sub.py", z / "mtest" / "d", out, json.dumps({"col": "f", "tau": TAU, "table": "fusedf.parquet"}), log=log_of(f"fs_{name}"), **env)
    print(f"{name}: {len(members)} members | {time.time() - t0:.0f}s | {out} | csv md5 {csv_md5(out)}", flush=True)
    return z / "mtest" / "d"


S24 = [("d10r53fh", "s20s_d10r53f", "cands_s2h.parquet", 2), ("s15s_d11", "s15s_d11", "cands_s2.parquet", 1),
       ("s15s_d12", "s15s_d12", "cands_s2.parquet", 1), ("s19s_g31", "s19s_g31", "cands_s2.parquet", 1),
       ("s17s_e22", "s17s_e22", "cands_s2.parquet", 1)]
S52A1 = [("d10tr53fh", "s28s_d10tr53f", "cands_s2h.parquet", 2), ("d10xr53fh", "s52s_d10xr53f", "cands_s2h.parquet", 2),
         ("s27s_d11h", "s27s_d11h", "cands_s2.parquet", 2), ("s28s_d12t", "s28s_d12t", "cands_s2.parquet", 2),
         ("s28s_g31t", "s28s_g31t", "cands_s2.parquet", 2), ("s28s_e22t", "s28s_e22t", "cands_s2.parquet", 2)]
F24 = fuse("s24_fuse5g", S24)
F52 = fuse("s52a_1_t", S52A1)
'''

STROKES_BUILD = r'''
SPEC = {"kind": "strokes", "rows": "sweep", "dend": 16, "xmargin": 16, "a_mode": "aw", "a_max": 16, "auto_K": True, "pick": "widest",
        "dot_len": 400, "stroke_nd": 0, "max_dot": 2000, "K": 3.5, "wgam": 1.0, "dec": {"max_jump": 256.0, "max_gap": 8}}
FINAL = OUT / "s52a1_with_strokes"
t0 = time.time()
run("build/strokes.py", json.dumps(SPEC), FINAL, log=log_of("build_gray"), BT_PRED=F24, BT_TABLE=F24 / "fusedf.parquet", BT_COL="f",
    BT_REF=OUT / "s24_fuse5g" / "submission.csv.zip", BT_ALT_MODES="rgb,rgba,pal,gray", BT_ALT_PRED=F52,
    BT_ALT_TABLE=F52 / "fusedf.parquet", BT_ALT_COL="f", SUB_NDIGITS=1, FAM_SET="all", MIN_PROB=0)
print(open(log_of("build_gray")).read().strip().splitlines()[-1], f"| {time.time() - t0:.0f}s")
'''

PLAIN_BUILD = r'''
FINAL = OUT / "s52a1_without_strokes"
FINAL.mkdir(parents=True, exist_ok=True)
ALT_MODES = {"rgb", "rgba", "pal", "gray"}
sys.path.insert(0, str(CODE))
os.environ.update(RG_WORK=str(WORK), RG_TMP=str(TMP), RG_DATA=str(DATA), RG_CODE=str(CODE))
from lib import data
mode = data.test_table().set_index("id")["mode"]


def read_rows(zpath):
    csv.field_size_limit(1 << 31)
    with zipfile.ZipFile(zpath) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline=""))
        next(r)
        return {row[0]: row[1] for row in r}


rows24 = read_rows(OUT / "s24_fuse5g" / "submission.csv.zip")
rows52 = read_rows(OUT / "s52a_1_t" / "submission.csv.zip")
ids = pd.read_csv(DATA / "sample_submission.csv", dtype={"id": str}).id.tolist()
sub = pd.DataFrame({"id": ids, "curves": [rows52[w] if mode.get(w) in ALT_MODES else rows24[w] for w in ids]})
with zipfile.ZipFile(FINAL / "submission.csv.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.writestr("submission.csv", sub.to_csv(index=False))
n_alt = int(sum(mode.get(w) in ALT_MODES for w in ids))
print(f"wells {len(sub)} | from the test-adapted fusion {n_alt} | from the s24 fusion {len(sub) - n_alt}")
'''

CHECK = r'''
zpath = FINAL / "submission.csv.zip"
sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"id": str})
csv.field_size_limit(1 << 31)
mspec = importlib.util.spec_from_file_location("official_metric", DATA / "metric.py")
metric = importlib.util.module_from_spec(mspec)
mspec.loader.exec_module(metric)
seen, n_curves, n_pts = [], [], []
with zipfile.ZipFile(zpath) as z, z.open(z.namelist()[0]) as fh:
    r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline=""))
    assert next(r) == ["id", "curves"]
    for wid, js in r:
        curves = metric._parse_curves(js, metric.ParticipantVisibleError, f"well {wid}")
        seen.append(wid)
        n_curves.append(len(curves))
        n_pts.append(sum(len(c) for c in curves))
assert seen == sample.id.tolist()
print(f"{zpath}: {os.path.getsize(zpath) / 1e9:.3f} GB zip | wells {len(seen)} | curves/well max {max(n_curves)} | "
      f"points/well max {max(n_pts)} | csv md5 {csv_md5(zpath)}")
'''


def check_clean(src, name):
    ast.parse(src)
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.COMMENT:
            raise SystemExit(f"{name}: comment in a cell")


def notebook(kind):
    cells = [SETUP.replace("{kind}", kind), RUNNER, INPUTS, PIPES, S24_PIPES, TF_PIPES, FUSE, STROKES_BUILD if kind == "strokes" else PLAIN_BUILD, CHECK]
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    for i, c in enumerate(cells):
        src = c.strip("\n")
        check_clean(src, f"{kind} cell {i}")
        nb.cells.append(nbformat.v4.new_code_cell(src))
    return nb


for kind, folder, fname in (("strokes", "s52a1_with_strokes", "s52a1_with_strokes.ipynb"), ("plain", "s52a1_without_strokes", "s52a1_without_strokes.ipynb")):
    os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    nbformat.write(notebook(kind), os.path.join(ROOT, folder, fname))
    print("written", os.path.join(ROOT, folder, fname))
