cd /workspace/rogii/work
D=/workspace/rogii/work/runs/merged/s06m2_c03_c04/val; T=/workspace/scratch/pkg/lfox.parquet
(SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/tau_a.log bash cpu.sh 8 tools/dec_eval.py $D $T wg_xa 0.3,0.4,0.45 wg_xa) &
(SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/tau_b.log bash cpu.sh 8 tools/dec_eval.py $D $T wg_xa03 0.3,0.35,0.4 wg_xa03) &
wait; echo "TAU DONE"
