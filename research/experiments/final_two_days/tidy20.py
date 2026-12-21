"""tidy-up of 12-20 on request: plan -> review -> delete, every entry logged with size, reason and the way to get it back.   tidy20.py plan | run"""
import os, sys, glob, time, shutil
W, S = "/workspace/rogii", "/workspace/scratch"; LOG = f"{W}/progress/deleted_1220.tsv"; PLAN = f"{W}/progress/tidy_1220_plan.tsv"; RT = f"{S}/repro_tools"; E = []
add = lambda paths, cat, how: E.extend((p, cat, how) for p in (paths if isinstance(paths, list) else [paths]) if os.path.lexists(p))
add(f"{W}/repro/upload2/rogii-curve-artifacts-v2", "upload_copy", f"tar copies of the artifacts for a Kaggle dataset that was never accepted (403): bash {RT}/upload_artifacts_v2.sh packs them again from repro/artifacts (10-20 min)")
for n, what in (("final_s75", "s75_th (public 0.9167)"), ("final_s90", "s81_rep26 and s82_nostroke (public 0.9071)")): add([f"{S}/repro_run/{n}/{d}" for d in ("tmp", "work", "out")], "finished_verification", f"working files of the finished rebuild of {what}; log kept (repro_run/{n}.log): bash {RT}/launch_{n}.sh (4 h CPU)")
add(f"{S}/repro_run/packtest", "finished_verification", "test of the packer: python repro_tools/pack_final.py <code folder>")
add([f"{S}/repro_run/final_s92/out"] + [p for p in glob.glob(f"{S}/repro_run/final_s92/tmp/fs/*") if os.path.basename(p) != "single_copy"] + [p for p in glob.glob(f"{S}/repro_run/final_s92/tmp/fx/*") if os.path.basename(p) != "strip_tab_x09"], "finished_verification", f"working files of the finished, bit-identical rebuild of s84 (the submitted file itself is kept in subs/s84_x09; log repro_run/final_s92.log): bash {RT}/launch_final_s92.sh (4.3 h CPU)")
for n in ("s52a_5_t", "s60_w2", "s60_w6", "s60_w12", "s61_bw1", "s61_bw3", "s62_c1", "s62_c3", "s63_w11", "s63_w15", "i7_0", "i7_2", "i7_4", "i7_4o", "i7_8", "dl_c0", "dl_c25", "dl_c50", "dl_c75", "dl_c100", "dl_P1_q75", "dl_P1_q100", "e8_0", "e8_1", "e8_2", "n2_new", "n2_old"):
    mf = f"{S}/pkg/mf_{n[3:] if n.startswith('dl_P1') else n}.txt"; add(f"{S}/fs/{n}", "test_fusion", f"fusion test, result in progress/research_log.md: NAME={n} MF={mf if os.path.exists(mf) else 'member list, see research_log'} TAU=0.35,0.4 bash {S}/pkg/fuse_final.sh (3-7 min CPU)")
add([f"{S}/fx/{n}" for n in ("rk_testA", "rk_test0", "rk_valA", "rk_valB", "rk_valE")], "feature_tables", f"input tables of the stroke ranker, variants / test side of s84 (repro/final_s92 rebuilds s84 without them): python {S}/fx/rk_feat.py <val|test> <dir> <alt12 dir> <conf dirs> i/3 (2-4 min CPU each)")
add([f"{S}/fx/{n}" for n in ("rk2n", "rk2n_t", "rk2B", "rk2C", "rk2E", "rk2M", "rk3", "rk_p0", "rk_p1", "rk_lab2", "th_val60", "alt12b", "alt_tabb")], "feature_tables", f"dropped variants of rankers and selectors (results in progress/forensics_1219.md sections 14-22): fx/rk_train2.py, rk_train3.py, th_feat.py, alt_side.py, alt_tab.py")
add([f"{S}/fx/{n}" for n in ("rd_x09", "rd_x09own", "rd_i02")], "feature_tables", f"row diagnosis of the unseen wells, only needed to build the edge tables strip_tab_x09 / strip_tab_x09own (kept): bash {S}/fx/frame_strips.sh (10 min CPU)")
KEEP = {"s84_x09", "s82_nostroke"}
for p in sorted(glob.glob(f"{W}/subs/*/submission.csv.zip")): n = p.split("/")[-2]; add(p, "submission_zip", "submission file of an older or unused variant; model files and manifest.json of the folder are kept; submitted ones can be downloaded from Kaggle; rebuild: " + {"s75_th": "repro/final_s75", "s81_rep26": "repro/final_s90"}.get(n, "spec in manifest.json with fx/build_sh.sh, or NAME/MF with pkg/fuse_final.sh")) if n not in KEEP else None
for r in ("d11x", "d12x", "e22x", "g31x"): add([f"{W}/work/runs/{r}", f"{W}/work/runs/merged/s52s_{r}"], "dropped_weights", "replicate model outside the final fusion (used in no package): cfg.json, run.py and src are kept in progress/runs_kept/ -> 8,000 steps (~2 h GPU), then pred_fvall.py / pred_ftest.py and the pipeline")
add([f"{W}/work/runs/i03_s202/{f}" for f in ("last.pt", "ema_003000.pt", "ema_006000.pt")], "dropped_weights", "unfinished filler model (6,000 of 30,000 steps), used nowhere: runs/i03_s202/run.py")
add([f"{W}/work/runs/i02_s201/{f}" for f in ["last.pt"] + [f"ema_{k:06d}.pt" for k in range(3000, 30000, 3000)]], "ema_snapshot", "intermediate states of i02_s201; the final one (ema_030000.pt, also repro/artifacts/models/i02_s201) is kept: runs/i02_s201/run.py (30,000 steps, 8 h GPU)")
for r in ("x09_s301", "x06_s302"): add([f"{W}/work/runs/{r}/{f}" for f in ("last.pt", "ema_004000.pt", "ema_008000.pt", "ema_012000.pt")], "ema_snapshot", f"intermediate states; the final one (ema_016000.pt, also repro/artifacts_s92/models/{r}) is kept: runs/{r}/run.py (16,000 steps, 4.3 h GPU)")
def size(p):
    a = f = n = 0
    if os.path.isfile(p) and not os.path.islink(p): s = os.lstat(p); return s.st_size, s.st_blocks * 512 if s.st_nlink == 1 else 0, 1
    for d, _, fs in os.walk(p):
        for x in fs: s = os.lstat(f"{d}/{x}"); a += s.st_size; n += 1; f += s.st_blocks * 512 if s.st_nlink == 1 else 0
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
if __name__ == "__main__":
    for p, _, _ in E: assert p.startswith((W + "/repro/upload2/", W + "/subs/", W + "/work/runs/", S + "/repro_run/", S + "/fs/", S + "/fx/")) and ".." not in p, p
    o = opened(); busy = [(p, x) for p, _, _ in E for x in o if x == p or x.startswith(p + "/")]
    if busy: print("IN USE, left out:", busy[:5])
    E = [e for e in E if e[0] not in {b[0] for b in busy}]; tot = {}; rows = []
    for p, c, h in E: a, f, n = size(p); rows.append((p, c, h, a, f, n)); t = tot.setdefault(c, [0, 0, 0]); t[0] += a; t[1] += f; t[2] += 1
    for c, (a, f, n) in tot.items(): print(f"{c:24s} {n:4d} entries | {a / 1e9:7.1f} GB, frees {f / 1e9:7.1f} GB")
    print("total frees", round(sum(r[4] for r in rows) / 1e9, 1), "GB")
    rows = [r for r in rows if r[4] > 0]
    if sys.argv[1] == "plan":
        with open(PLAN, "w") as fh: fh.write("path\tcategory\tbytes\tfrees\tfiles\tregenerate\n"); fh.writelines(f"{p}\t{c}\t{a}\t{f}\t{n}\t{h}\n" for p, c, h, a, f, n in rows)
    else:
        K = f"{W}/progress/runs_kept"; new = not os.path.exists(LOG); fh = open(LOG, "a", buffering=1)
        if new: fh.write("deleted_utc\tpath\tkind\tbytes\tfiles\tcategory\tregenerate\tstatus\n")
        for p, c, h, a, f, n in rows:
            if c == "dropped_weights" and os.path.isdir(p) and "/merged/" not in p:          # the recipe of a deleted model stays
                os.makedirs(f"{K}/{os.path.basename(p)}", exist_ok=True)
                for x in os.listdir(p):
                    if x.endswith((".py", ".json", ".jsonl", ".log")): shutil.copy2(f"{p}/{x}", f"{K}/{os.path.basename(p)}/{x}")
                if os.path.isdir(f"{p}/src"): shutil.copytree(f"{p}/src", f"{K}/{os.path.basename(p)}/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
            kind = "dir" if os.path.isdir(p) and not os.path.islink(p) else "file"
            try: shutil.rmtree(p) if kind == "dir" else os.unlink(p); st = "deleted"
            except Exception as ex: st = f"FAILED {ex!r}"[:150]
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}\t{p}\t{kind}\t{a}\t{n}\t{c}\t{h}\t{st}\n")
        print("log:", LOG)
