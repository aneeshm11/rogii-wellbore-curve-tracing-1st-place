"""Reproducibility folder of a final stroke file that adds independent members to the s52a1 composition (tooling only, not shipped).
  python make_final.py <name> '<json>'
json: {"imembers": [[run, pipeline, weight], ...],            independent members appended to the six test-adapted members
       "bw_imembers": [[run, pipeline, weight], ...],         optional: the same members appended to the s24 family for 1-bit wells
       "fusion": "s65_x", "bw_fusion": "s66_x"}               names of the test fusions (as in fs/<name>_t)
Writes repro/<name>/{code, rogii_<name>.ipynb}, exports the members' checkpoints and links their dumps into repro/artifacts.
The code folder is a copy of repro/s52a1_with_strokes/code with configs/lineage.json and configs/dumps.json extended; every earlier
entry of both files is asserted to be unchanged."""
import os, sys, json, shutil, subprocess
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = "/workspace/rogii/repro"
R = "/workspace/rogii/work/runs"
ART = f"{REPRO}/artifacts"
name, spec = sys.argv[1], json.loads(sys.argv[2])
IM = [tuple(x) for x in spec["imembers"]]
BW = [tuple(x) for x in spec.get("bw_imembers", [])]
runs = []
for r, _, _ in IM + BW:
    if r not in runs:
        runs.append(r)
dst = f"{REPRO}/{name}"
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(f"{REPRO}/s52a1_with_strokes", dst, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
code = f"{dst}/code"

sys.path.insert(0, HERE)
import pack_gpu
old_lin = json.load(open(f"{code}/configs/lineage.json")); old_dumps = json.load(open(f"{code}/configs/dumps.json"))
old_strands = json.load(open(f"{code}/configs/strands.json"))
pack_gpu.LINEAGE = pack_gpu.LINEAGE + runs
pack_gpu.MEMBERS = pack_gpu.MEMBERS + runs
lin, dumps, strands = pack_gpu.configs(code)
assert lin[:len(old_lin)] == old_lin, "an earlier lineage entry changed"
assert dumps[:len(old_dumps)] == old_dumps, "an earlier dump entry changed"
assert strands == old_strands, "strands changed"
for item in lin[len(old_lin):]:
    c = item["cfg"]
    print("lineage +", item["name"], item["lib"], {k: c.get(k) for k in ("init", "steps", "seed", "pseudo", "pseudo_min_clean", "p_dash", "lr")})
for d in dumps[len(old_dumps):]:
    print("dump +", d)

import torch
for r in ([] if os.environ.get("NOART") else runs):
    src = f"{R}/{r}/final.pt"
    if not os.path.exists(src):
        src = sorted(p for p in os.listdir(f"{R}/{r}") if p.startswith("ema_"))[-1]
        src = f"{R}/{r}/{src}"
    out = f"{ART}/models/{r}/final.pt"
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        s = torch.load(src, map_location="cpu", weights_only=False)
        torch.save({"ema": s["ema"], "cfg": s["cfg"], "step": s.get("step")}, out + ".part"); os.replace(out + ".part", out)
        t = torch.load(out, map_location="cpu", weights_only=False)
        assert len(t["ema"]) == len(s["ema"]) and all(torch.equal(t["ema"][k], s["ema"][k]) for k in s["ema"])
        print("model +", r, "from", os.path.basename(src), "step", s.get("step"), round(os.path.getsize(out) / 2 ** 20), "MB")
    for tag in ("fvall", "ftest"):
        o = f"{ART}/dumps/{r}/pred_{tag}"
        if not os.path.exists(o):
            assert os.path.exists(f"{R}/{r}/pred_{tag}/DONE"), f"dump {r} {tag} not finished"
            os.makedirs(os.path.dirname(o), exist_ok=True)
            subprocess.check_call(["cp", "-al", f"{R}/{r}/pred_{tag}", o])
            print("dump link +", o, len(os.listdir(o)), "files")

src = open(f"{HERE}/make_nb.py").read()
src = src[:src.index("for kind, folder, fname in")]
g = {"__name__": "make_nb_parts"}
argv = sys.argv; sys.argv = ["make_nb.py", REPRO]
exec(compile(src, "make_nb.py", "exec"), g)
sys.argv = argv


def rep(text, a, b):
    assert text.count(a) == 1, (a, text.count(a))
    return text.replace(a, b)


INPUTS = rep(g["INPUTS"], 'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\n',
             'TF_MODELS = ["d10t", "d10x", "d11h", "d12t", "g31t", "e22t"]\nI_MODELS = ' + json.dumps(runs) + "\n")
INPUTS = rep(INPUTS, "for m in S24_MODELS + TF_MODELS:", "for m in S24_MODELS + TF_MODELS + I_MODELS:")
STAGE_B = rep(g["STAGE_B"], "train_models(TF_MODELS)", "train_models(TF_MODELS + I_MODELS)")
STAGE_B = rep(STAGE_B, "dump_models(TF_MODELS)", "dump_models(TF_MODELS + I_MODELS)")
STAGE_B = rep(STAGE_B, 'print("test-adapted members:", TF_MODELS)', 'print("test-adapted members:", TF_MODELS, "| independent members:", I_MODELS)')
pipes = []
for r, pn, _ in IM + BW:
    if (pn, r) not in pipes:
        pipes.append((pn, r))
TF_PIPES = g["TF_PIPES"].rstrip("\n") + "\nfor pn, m in (" + "".join(f'("{pn}", "{r}"), ' for pn, r in pipes) + "):\n    pipeline(pn, [m])\n"
fus = spec["fusion"]
FUSE_TF = rep(g["FUSE_TF"], 'F52, _ = fuse("s52a_1_t", S52A1)\n',
              "SFIN = S52A1 + [" + ", ".join(f'("{pn}", "{pn}", "cands_s2.parquet", {w})' for _, pn, w in IM) + "]\n"
              + f'F52, _ = fuse("{fus}_t", SFIN)\n')
GRAY = rep(g["STROKES_BUILD"], 'FINAL = OUT / "s52a1_with_strokes"', f'FINAL = OUT / "{name}"')
if BW:
    bfus = spec["bw_fusion"]
    FUSE_TF += ("S61 = S24 + [" + ", ".join(f'("{pn}", "{pn}", "cands_s2.parquet", {w})' for _, pn, w in BW) + "]\n"
                + f'F61, _ = fuse("{bfus}_t", S61)\n')
    GRAY = rep(GRAY, 'BT_PRED=F24, BT_TABLE=F24 / "fusedf.parquet"', 'BT_PRED=F61, BT_TABLE=F61 / "fusedf.parquet"')
    GRAY = rep(GRAY, 'BT_REF=OUT / "s24_fuse5g" / "submission.csv.zip"', f'BT_REF=OUT / "{bfus}_t" / "submission.csv.zip"')
cells = [g["SETUP"].replace("{kind}", "strokes"), g["RUNNER"], INPUTS, g["GPU_STAGES"], g["STAGE_A"], g["PIPES"], g["S24_PIPES"], g["FUSE"],
         STAGE_B, TF_PIPES, FUSE_TF, GRAY, g["CHECK"]]
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
for i, c in enumerate(cells):
    s = c.strip("\n")
    g["check_clean"](s, f"{name} cell {i}")
    nb.cells.append(nbformat.v4.new_code_cell(s))
nbformat.write(nb, f"{dst}/rogii_{name}.ipynb")
launch = f"""#!/usr/bin/env bash
set -uo pipefail
T=/workspace/scratch/repro_run/{name}
mkdir -p $T
cd $T
export RG_DATA=/workspace/rogii/data RG_CODE={dst}/code RG_ART={ART}
export RG_PREP={ART}/prep RG_WORK=$T/work RG_TMP=$T/tmp RG_OUT=$T/out RG_PYTHON=/workspace/env/bin/python
export PYTHONPATH=/workspace/scratch/repro_tools/mask TMPDIR=/workspace/scratch OMP_NUM_THREADS=2
exec /workspace/env/bin/python /workspace/scratch/repro_tools/run_nb.py {dst}/rogii_{name}.ipynb
"""
open(f"{HERE}/launch_{name}.sh", "w").write(launch)
print("written", f"{dst}/rogii_{name}.ipynb", "| launcher", f"{HERE}/launch_{name}.sh")
