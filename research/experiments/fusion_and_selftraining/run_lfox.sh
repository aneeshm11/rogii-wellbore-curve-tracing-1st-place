cd /workspace/rogii/work
D=/workspace/rogii/work/runs/merged/s06m2_c03_c04/val; T=/workspace/scratch/pkg/lfox.parquet
FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/s2_lfox.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lfox.py $D $T
(for c in lfo_xa wg_xa only_xa; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfox_a.log bash cpu.sh 8 tools/dec_eval.py $D $T $c 0.35 "$c"; done) &
(for c in lfo_xc wg_xc only_xc; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfox_b.log bash cpu.sh 8 tools/dec_eval.py $D $T $c 0.35 "$c"; done) &
wait; echo "LFOX DONE"
