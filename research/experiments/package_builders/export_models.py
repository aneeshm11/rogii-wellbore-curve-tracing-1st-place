import os, sys, torch, hashlib, json
R = "/workspace/rogii/work/runs"
OUT = "/workspace/rogii/repro/artifacts/models"
L = ["c01_r3", "c03_long", "c04_st", "c05_st", "c10_long", "c11_st", "c12_long", "d10_cst", "d11_cst", "d12_cst", "g31_cst", "e22_cst",
     "r51_rib", "r53_ribc", "d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]
rep = {}
for m in L + ["a01r_init_r3"]:
    src = "/workspace/rogii/work/weights/a01r_init_r3.pt" if m == "a01r_init_r3" else f"{R}/{m}/final.pt"
    dst = f"{OUT}/a01r_init_r3.pt" if m == "a01r_init_r3" else f"{OUT}/{m}/final.pt"
    if os.path.exists(dst):
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    s = torch.load(src, map_location="cpu", weights_only=False)
    c = {"ema": s["ema"], "cfg": s["cfg"], "step": s.get("step")}
    torch.save(c, dst + ".part"); os.replace(dst + ".part", dst)
    t = torch.load(dst, map_location="cpu", weights_only=False)
    same = all(torch.equal(t["ema"][k], s["ema"][k]) for k in s["ema"]) and len(t["ema"]) == len(s["ema"])
    rep[m] = dict(step=c["step"], mb=round(os.path.getsize(dst) / 2**20), ema_identical=same)
    print(m, rep[m], flush=True)
json.dump(rep, open(f"{OUT}/export_report.json", "w"), indent=1)
print("EXPORT DONE", flush=True)
