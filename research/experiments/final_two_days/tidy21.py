"""second tidy-up of 12-20 (after the last submission) on request: plan -> review -> delete, every entry logged in progress/deleted_1220.tsv.   tidy21.py plan1 | run1 | plan2 | run2
 1 = redundant now; 2 = intermediate results of the final file, only after its score is in"""
import os, sys, glob, time, shutil, re
from concurrent.futures import ThreadPoolExecutor
gs = lambda p: os.lstat(p).st_size
W, S = "/workspace/rogii", "/workspace/scratch"; LOG = f"{W}/progress/deleted_1220.tsv"; RUN = f"{W}/work/runs"; PK = f"{W}/repro/artifacts_s92"; E = []; KEEP = {"s96_pool", "s84_x09", "s82_nostroke", "s95b_pool", "s95c_pool"}
def add(paths, cat, how, files=None):
    for p in (paths if isinstance(paths, list) else [paths]):
        if os.path.lexists(p): E.append((p, cat, how, files))
if sys.argv[1].endswith("1"):
    SAME = ["c01_r3", "c03_long", "c04_st", "c05_st", "c10_long", "c11_st", "c12_long", "d10_cst", "d10t", "d10x", "d11_cst", "d11h", "d12_cst", "d12t", "e22_cst", "e22t", "g31_cst", "g31t", "i02_s201", "r51_rib", "r53_ribc", "x03_s303", "x06_s302", "x09_s301"]
    for m in SAME:
        assert os.path.exists(f"{PK}/models/{m}/final.pt"), m
        add(sorted(glob.glob(f"{RUN}/{m}/*.pt")), "checkpoint_in_package", f"final weights are kept, checked tensor by tensor on 12-20 16:00: repro/artifacts_s92/models/{m}/final.pt; lost: optimizer state and intermediate steps (retrain with the package, RUN_TRAIN)")
    add(f"{W}/work/weights/a01r_init_r3.pt", "checkpoint_in_package", "identical weights: repro/artifacts_s92/models/a01r_init_r3.pt (529 of 529 tensors); lost: optimizer state")
    add([f"{RUN}/x04_s304", f"{RUN}/i03_s202"], "dropped_weights", "unfinished filler trainings, used nowhere; recipe (cfg, run.py, src, logs) in progress/runs_kept/")
    for p in sorted(glob.glob(f"{RUN}/*/pred_*")):
        if os.path.isdir(p) and "/merged/" not in p: add(p, "predictions", "raw predictions; those of the final method are kept in repro/artifacts_s92/dumps; others: the pred_*.py next to it (35-60 min GPU)")
    add([f"{RUN}/{m}" for m in ("d10r53f_cst", "d10tr53f_cst", "d10xr53f_cst")], "predictions", "predictions with transplanted bundle strands: cell 9 of repro/final_s96 writes them again (CPU, minutes)")
    add(f"{RUN}/floor", "predictions", "noise-floor test of 12-06, results in progress/research_log.md")
    add(sorted(glob.glob(f"{RUN}/merged/*")), "candidate_tables", "candidate tables: cells 5 and 9 of repro/final_s96 build them again from repro/artifacts_s92/dumps (1-2 h CPU)")
    def data(d): return [f"{a}/{x}" for a, _, fs in os.walk(d) for x in fs if x.endswith((".npz", ".npy", ".ubj", ".pkl", ".pyc")) or (x.endswith(".parquet") and gs(f"{a}/{x}") > 1e6 and x != "inkall.parquet")]
    for p in sorted(glob.glob(f"{S}/fx/*")):
        if os.path.isdir(p) and not os.path.islink(p): q = data(p)
        else: q = [p] if p.endswith((".npz", ".npy", ".ubj", ".pkl")) or (p.endswith(".parquet") and gs(p) > 1e6 and os.path.basename(p) != "inkall.parquet") else []
        if q: add(p, "feature_tables", "working tables of selectors and tests (scripts, logs, small result tables and pictures are kept): the script of the same name in scratch/rogii/fx, or cells 10-13 of repro/final_s96; results in progress/research_log.md and forensics_1219.md", q)
    add(sorted(glob.glob(f"{S}/fs/*")), "fusions", "fused predictions: cell 10 of the packages final_s96 / final_s92, or scratch/rogii/pkg/fuse_final.sh (3-7 min CPU)")
    for p in sorted(glob.glob(f"{W}/subs/**/submission.csv.zip", recursive=True)):
        if p[len(W) + 6:].split("/")[0] not in KEEP: add(p, "submission_zip", "older submission file; manifest and model files of the folder are kept; submitted ones can be downloaded from Kaggle")
    add([f"{W}/repro/reference", f"{W}/repro/outputs"], "submission_zip", "reference and rebuilt files of the packages of 12-15 (s52a1, public 0.9128 / 0.9078), replaced by s96 / s84 / s82: repro/s52a1_with_strokes and repro/s52a1_without_strokes rebuild them")
    add(f"{W}/repro/upload", "upload_copy", "hard links for the Kaggle dataset of 12-15 that was never accepted: repro_tools/upload_artifacts_v2.sh")
    add([f"{S}/bundle/r51_s1000.pt", f"{S}/bundle/r53_s2000.pt"], "checkpoint_in_package", "early snapshots of the bundle models; the final ones are in repro/artifacts_s92/models/r51_rib and r53_ribc")
    add([f"{S}/dup/store", f"{S}/dup/store_old"], "feature_tables", "scans with only the first copy visible: final/make_masked.py of the package (1 min)")
    big = [f"{a}/{x}" for d in ("diag", "plan", "a01_like", "e12vall_view", "g1", "pkg", "lift", "agentB") for a, _, fs in os.walk(f"{S}/{d}") for x in fs if x.endswith((".npz", ".npy", ".parquet", ".pkl")) and gs(f"{a}/{x}") > 3e6] + [p for p in glob.glob(f"{S}/*.parquet") if gs(p) > 3e6]
    for d in sorted({p[len(S) + 1:].split("/")[0] for p in big}): add(f"{S}/{d}", "feature_tables", "tables of early December's diagnoses (reports, scripts and logs are kept)", [p for p in big if p[len(S) + 1:].split("/")[0] == d])
else:
    assert "complete" in open(f"{S}/gpu2/submit_s96.log").read().lower(), "no score yet"
    add(f"{S}/repro_run/final_s95c", "finished_run", "intermediate results of the final file s96 (file kept in subs/s96_pool, log repro_run/final_s95c.log): bash repro_tools/launch_verify_s96.sh runs the package repro/final_s96 from scratch (about 5 h CPU, 30 GB)")
    add(f"{S}/repro_run/final_s96", "finished_run", "second copy of the final file (kept in subs/s96_pool)")
    add(f"{S}/repro_run/final_s92", "finished_run", "intermediate results of the bit-identical rebuild of s84 (file kept in subs/s84_x09, log repro_run/final_s92.log): bash repro_tools/launch_final_s92.sh (4 h CPU)")
    add([f"{W}/subs/s95b_pool/submission.csv.zip", f"{W}/subs/s95c_pool/submission.csv.zip"], "submission_zip", "unsubmitted variants of s96 (fallback without x03's wells; strokes K 8.5); manifest, README kept: packages repro/final_s95b and repro/final_s95c")
def size(p, files):
    a = f = n = 0
    for x in (files if files is not None else [p] if os.path.isfile(p) and not os.path.islink(p) else (f"{d}/{y}" for d, _, fs in os.walk(p) for y in fs)): s = os.lstat(x); a += s.st_size; n += 1; f += s.st_size if s.st_nlink == 1 else 0
    return a, f, n
def opened():
    o = set()
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                for q in [f"/proc/{pid}/cwd"] + [f"/proc/{pid}/fd/{x}" for x in os.listdir(f"/proc/{pid}/fd")]:
                    try: o.add(os.readlink(q))
                    except OSError: pass
            except OSError: pass
    return {x for x in o if x.startswith((W, S))}
def drop(r):
    p, c, h, files, a, f, n = r
    if c == "dropped_weights" and os.path.isdir(p):
        K = f"{W}/progress/runs_kept/{os.path.basename(p)}"; os.makedirs(K, exist_ok=True); [shutil.copy2(f"{p}/{x}", f"{K}/{x}") for x in os.listdir(p) if x.endswith((".py", ".json", ".jsonl", ".log"))]
        if os.path.isdir(f"{p}/src"): shutil.copytree(f"{p}/src", f"{K}/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    try:
        if files is not None:
            for x in files: os.unlink(x)
            for d, _, _ in sorted(os.walk(p), key=lambda t: -len(t[0])) if os.path.isdir(p) else []:
                if not os.listdir(d): os.rmdir(d)
        elif os.path.isdir(p) and not os.path.islink(p): shutil.rmtree(p)
        else: os.unlink(p)
        st = "deleted"
    except Exception as ex: st = f"FAILED {ex!r}"[:150]
    return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}\t{p}\t{'files in folder' if files is not None and os.path.isdir(p) else 'entry'}\t{a}\t{n}\t{c}\t{h}\t{st}\n"
if __name__ == "__main__":
    for p, *_ in E: assert p.startswith((f"{RUN}/", f"{W}/subs/", f"{W}/repro/reference", f"{W}/repro/outputs", f"{W}/repro/upload", f"{W}/work/weights/", f"{S}/")) and ".." not in p and p.count("/") >= 5, p
    o = opened(); busy = {p for p, *_ in E for x in o if x == p or x.startswith(p + "/")}; print("in use, left out:", busy or "nothing"); R = [(p, c, h, fl, *size(p, fl)) for p, c, h, fl in E if p not in busy]; R = [r for r in R if r[6] > 0 or os.path.isdir(r[0])]; tot = {}
    for r in R: t = tot.setdefault(r[1], [0, 0, 0, 0]); t[0] += r[4]; t[1] += r[5]; t[2] += r[6]; t[3] += 1
    for c, (a, f, n, k) in sorted(tot.items(), key=lambda t: -t[1][0]): print(f"{c:24s} {k:4d} entries {n:7d} files | {a / 1e9:6.1f} GB, of that only here {f / 1e9:6.1f} GB")
    print(f"total {sum(r[4] for r in R) / 1e9:.1f} GB, only here {sum(r[5] for r in R) / 1e9:.1f} GB")
    if sys.argv[1].startswith("run"):
        t0 = time.time(); fh = open(LOG, "a", buffering=1)
        with ThreadPoolExecutor(8) as ex:
            for l in ex.map(drop, R): fh.write(l)
        bad = [r[0] for r in R if r[3] is None and os.path.lexists(r[0])]; print(f"deleted and logged in {LOG} | {time.time() - t0:.0f}s | not deleted: {bad or 'nothing'}")
