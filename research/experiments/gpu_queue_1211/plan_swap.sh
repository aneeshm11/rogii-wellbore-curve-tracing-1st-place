#!/usr/bin/env bash
# after the yardstick driver appends the arms to GPU 4's plan: run hf_sth (hard wells: validates the production recipe) before hf_stm (control)
Q=/workspace/scratch/q1211; F=$Q/plan_g4b.txt
until grep -q "appended" /workspace/scratch/g1/yard_driver.out 2>/dev/null; do sleep 30; done
sleep 5
/workspace/env/bin/python -I - <<'PY'
p = "/workspace/scratch/q1211/plan_g4b.txt"; L = open(p).read().splitlines()
i_m = [i for i, l in enumerate(L) if l.startswith("train hf_stm ")]; i_h = [i for i, l in enumerate(L) if l.startswith("train hf_sth ")]
assert len(i_m) == 1 and len(i_h) == 1 and i_h[0] == i_m[0] + 2 and L[i_m[0] + 1] == "dump hf_stm fvall,fhf" and L[i_h[0] + 1] == "dump hf_sth fvall,fhf", L
a = i_m[0]; L[a:a + 4] = L[a + 2:a + 4] + L[a:a + 2]
open(p, "w").write("\n".join(L) + "\n"); print("swapped: hf_sth before hf_stm")
PY
echo "$(date -u +%H:%M:%S) plan_g4b now:"; cut -c1-80 $F
