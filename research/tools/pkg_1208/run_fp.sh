cd /workspace/rogii/work
D=/workspace/rogii/work/runs/merged/s06m2_c03_c04/val; T=/workspace/scratch/pkg/fp.parquet
FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/s2_fp.log bash cpu.sh 8 /workspace/scratch/pkg/s2_fp.py $D $T
(SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/fp_a.log bash cpu.sh 8 tools/dec_eval.py $D $T wg_fp 0.35 wg_fp) &
(SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/fp_b.log bash cpu.sh 8 tools/dec_eval.py $D $T lfo_fp 0.35 lfo_fp) &
wait; echo "FP DONE"
