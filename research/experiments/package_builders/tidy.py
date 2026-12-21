"""Tidy-up of redundant large files (tooling). Writes a plan; with --delete removes exactly the planned items and logs them.
  python tidy.py plan            -> /workspace/rogii/progress/tidy_1215_plan.tsv
  python tidy.py delete          -> deletes the plan's items, log /workspace/rogii/progress/deleted_1215.tsv
"""
import os, sys, time, shutil, filecmp, csv

W = "/workspace/rogii/work"
RUNS = f"{W}/runs"
SUBS = "/workspace/rogii/subs"
S = "/workspace/scratch"
PLAN = "/workspace/rogii/progress/tidy_1215_plan.tsv"
LOG = "/workspace/rogii/progress/deleted_1215.tsv"

LINEAGE = ["c01_r3", "c03_long", "c04_st", "c05_st", "c10_long", "c11_st", "c12_long", "d10_cst", "d11_cst", "d12_cst", "g31_cst", "e22_cst",
           "r51_rib", "r53_ribc", "d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
XCHAIN = ["d12x", "d11x", "g31x", "e22x"]
TRANSPLANTS = ["d10r53f_cst", "d10tr53f_cst", "d10xr53f_cst"]
KEEP_RUNS = set(LINEAGE + XCHAIN + TRANSPLANTS)
KEEP_MERGED = {"s13s_d10", "s20s_d10r53f", "s15s_d11", "s15s_d12", "s19s_g31", "s17s_e22", "s28s_d10t", "s28s_d10tr53f", "s52s_d10x",
               "s52s_d10xr53f", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t", "s52s_d12x", "s52s_d11x", "s52s_g31x", "s52s_e22x"}
KEEP_PSEUDO = {"s04m_h06_l02", "s06_carve", "s11_h06_l02", "s13_h06_l02", "s14_h06_l02", "s14_carve", "s24_carve", "s24_carve_t"}
KEEP_SUBS = {"s52a_1_pm_j256", "s24_fuse5g", "s52a_1_t", "s52a_5_pm_j256_K42", "s52a_1_pm_j256_K42"}
KEEP_FS = {"s24_fuse5g", "s52a_1_t", "s52a_5_t"}
SCRATCH_DEL = ["pw_carve", "pw_s06c", "fz", "pw_s04m", "trim", "pw_c01r3_h06_l02", "merge", "geo", "pseudo_test_h0.6_l0.2", "tiff", "rootcause",
               "mp_smoke", "pseudo_b12_h0.6_l0.2", "pseudo_b12_h0.75_l0.1", "floor_0.01", "floor_0.05", "viz", "viz2", "ocr", "pylibs", "rt_s06m2",
               "zoomval", "zoomtest", "diag/L5_leakshift", "diag/F4_metricrisk", "diag/F1_tracing", "diag/F3_fusionrule", "diag/L1_metric",
               "diag/F2_coverage", "diag/L9_architecture", "g1/dots_test.parquet", "g1/dots_b12.parquet", "g1/dots_b12_oof.parquet"]
SCRATCH_PREFIX_DEL = ("mcv_", "early_")

REGEN = {
    "last_copy": "byte-identical copy of final.pt in the same folder (checked with filecmp before deletion): nothing to regenerate",
    "ema_snapshot": "intermediate EMA snapshot: retrain the run from runs/<run>/cfg.json with runs/<run>/run.py (library snapshot runs/<run>/src kept)",
    "dropped_weights": "weights of a dropped experiment: retrain from runs/<run>/cfg.json with runs/<run>/run.py (library snapshot kept)",
    "dropped_dumps": "inference dumps of a dropped experiment: retrain, then re-run runs/<run>/pred_<tag>.py (kept) or tools/mkrun dump",
    "merged_pipeline": "PN=<name> MEMBERS=<run> bash /workspace/scratch/pkg/pipe_genN.sh (needs the member dumps)",
    "pseudo_set": "tools/make_pseudo.py + tools/pseudo_merge.py from the source fusion named in progress/research_log.md",
    "sub_file": "rebuild with the build command recorded in progress/research_log.md (g1/build_test.py spec or pkg/fuse_final.sh); scored copies are on Kaggle",
    "fusion_dir": "NAME=<name> MF=pkg/mf_<name>.txt TAU=0.35 [FILL=1 SKIPVAL=1] bash /workspace/scratch/pkg/fuse_final.sh",
    "scratch_analysis": "analysis / diagnostic output of a closed experiment (progress/research_log.md names the script that wrote it)",
    "scratch_tmp": "temporary folder older than one day (metric kernel unpacks, pool temp files): nothing to regenerate",
    "duplicate_init": "byte-identical copy of work/weights/a01r_init_r3.pt (kept): nothing to regenerate",
}


def size_of(p):
    if os.path.islink(p) or os.path.isfile(p):
        return os.lstat(p).st_size, 1
    tot, n = 0, 0
    for root, dirs, files in os.walk(p):
        for f in files:
            try:
                tot += os.lstat(os.path.join(root, f)).st_size
                n += 1
            except OSError:
                pass
    return tot, n


def plan():
    items = []
    for r in sorted(os.listdir(RUNS)):
        d = f"{RUNS}/{r}"
        if r == "merged" or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = f"{d}/{f}"
            if f == "last.pt":
                if r in KEEP_RUNS:
                    if os.path.exists(f"{d}/final.pt") and filecmp.cmp(p, f"{d}/final.pt", shallow=False):
                        items.append((p, "last_copy"))
                else:
                    items.append((p, "dropped_weights"))
            elif f.startswith("ema_") and f.endswith(".pt"):
                items.append((p, "ema_snapshot"))
            elif r not in KEEP_RUNS and f == "final.pt":
                items.append((p, "dropped_weights"))
            elif r not in KEEP_RUNS and os.path.isdir(p) and (f.startswith("pred_") or f in ("rib", "ribcol")):
                items.append((p, "dropped_dumps"))
            elif r not in KEEP_RUNS and os.path.isfile(p) and os.path.getsize(p) > 50 * 2**20:
                items.append((p, "dropped_weights"))
    for m in sorted(os.listdir(f"{RUNS}/merged")):
        if m not in KEEP_MERGED:
            items.append((f"{RUNS}/merged/{m}", "merged_pipeline"))
    for ps in sorted(os.listdir(f"{W}/pseudo")):
        if ps not in KEEP_PSEUDO:
            items.append((f"{W}/pseudo/{ps}", "pseudo_set"))
    for sd in sorted(os.listdir(SUBS)):
        if sd in KEEP_SUBS or not os.path.isdir(f"{SUBS}/{sd}"):
            continue
        for f in sorted(os.listdir(f"{SUBS}/{sd}")):
            p = f"{SUBS}/{sd}/{f}"
            if f.startswith("submission.csv.zip") or (os.path.isfile(p) and os.path.getsize(p) > 50 * 2**20):
                items.append((p, "sub_file"))
    for z in sorted(os.listdir(f"{S}/fs")):
        if z not in KEEP_FS:
            items.append((f"{S}/fs/{z}", "fusion_dir"))
    for x in SCRATCH_DEL:
        if os.path.lexists(f"{S}/{x}"):
            items.append((f"{S}/{x}", "scratch_analysis"))
    now = time.time()
    for x in sorted(os.listdir(S)):
        p = f"{S}/{x}"
        if x.startswith(SCRATCH_PREFIX_DEL):
            items.append((p, "scratch_analysis"))
        elif x.startswith("tmp") and os.path.isdir(p) and now - os.lstat(p).st_mtime > 86400:
            items.append((p, "scratch_tmp"))
    a, b = f"{S}/a01r_init_r3.pt", f"{W}/weights/a01r_init_r3.pt"
    if os.path.exists(a) and filecmp.cmp(a, b, shallow=False):
        items.append((a, "duplicate_init"))
    rows = []
    for p, cat in items:
        sz, n = size_of(p)
        rows.append((p, "dir" if os.path.isdir(p) and not os.path.islink(p) else "file", sz, n, cat, REGEN[cat]))
    with open(PLAN, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["path", "kind", "bytes", "files", "category", "regenerate"])
        w.writerows(rows)
    tot = {}
    for r in rows:
        tot.setdefault(r[4], [0, 0, 0])
        tot[r[4]][0] += r[2]; tot[r[4]][1] += 1; tot[r[4]][2] += r[3]
    for k, (b_, n, nf) in sorted(tot.items(), key=lambda x: -x[1][0]):
        print(f"{k:18s} {b_ / 2**30:8.1f} GB  {n:5d} items  {nf:7d} files")
    print(f"{'TOTAL':18s} {sum(v[0] for v in tot.values()) / 2**30:8.1f} GB  {len(rows)} items")


def delete():
    rows = list(csv.reader(open(PLAN), delimiter="\t"))[1:]
    with open(LOG, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["deleted_utc", "path", "kind", "bytes", "files", "category", "regenerate", "status"])
        freed = 0
        for p, kind, b_, n, cat, regen in rows:
            st = "missing"
            try:
                if os.path.islink(p) or os.path.isfile(p):
                    os.remove(p); st = "deleted"
                elif os.path.isdir(p):
                    shutil.rmtree(p); st = "deleted"
            except Exception as e:
                st = "error " + repr(e)[:120]
            if st == "deleted":
                freed += int(b_)
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), p, kind, b_, n, cat, regen, st])
            f.flush()
    print(f"freed {freed / 2**30:.1f} GB, log {LOG}")


if __name__ == "__main__":
    {"plan": plan, "delete": delete}[sys.argv[1]]()
