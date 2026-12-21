#!/usr/bin/env bash
# after plan_swap (hf_sth before hf_stm): insert the 1-bit / palette specialist arm hf_bp right after hf_sth's dump on GPU 4
Q=/workspace/scratch/q1211; F=$Q/plan_g4b.txt
until grep -q "swapped" $Q/plan_swap.out 2>/dev/null; do sleep 30; done
sleep 3
BPL='train hf_bp hf_r0 13000 {"init":"/workspace/rogii/work/runs/hf_r0/final.pt","lr":0.0001,"warmup":300,"exclude_ids":"/workspace/scratch/plan/hf925_ids.parquet","pseudo":"/workspace/rogii/work/pseudo/yd_plushard","pseudo_min_clean":0.2,"seed":111,"mode_boost":{"bw":4.0,"pal":4.0}}'
/workspace/env/bin/python -I - "$BPL" <<'PY'
import sys
p = "/workspace/scratch/q1211/plan_g4b.txt"; L = open(p).read().splitlines()
i = [k for k, l in enumerate(L) if l == "dump hf_sth fvall,fhf"]; assert len(i) == 1, L
L[i[0] + 1:i[0] + 1] = [sys.argv[1], "dump hf_bp fvall,fhf"]
open(p, "w").write("\n".join(L) + "\n"); print("inserted hf_bp after hf_sth")
PY
echo "$(date -u +%H:%M:%S) plan_g4b now:"; cut -c1-90 $F
