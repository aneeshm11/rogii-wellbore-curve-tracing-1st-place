cd /workspace/rogii/work
D=/workspace/rogii/work/runs/merged/s13s_d10/val; T=/workspace/scratch/pkg/lfod.parquet
FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/s2_lfod.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lfod.py $D $T
(for c in wg lfo; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfod_a.log bash cpu.sh 8 tools/dec_eval.py $D $T $c 0.35 "d10_$c"; done) &
(for c in lfo_xa wg_xa; do SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/lfod_b.log bash cpu.sh 8 tools/dec_eval.py $D $T $c 0.35 "d10_$c"; done) &
wait; echo "LFOD DONE"
