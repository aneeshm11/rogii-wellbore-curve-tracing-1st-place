cd /workspace/rogii/work
for r in c01_r3 c04_st; do
  FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=/workspace/rogii/work/logs/sg_$r.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lab.py runs/$r/pred_fvall /workspace/scratch/pkg/single_$r.parquet base &
done; wait
for r in c01_r3 c04_st; do
  SUB_NDIGITS=1 LOG=/workspace/rogii/work/logs/sg_$r.log bash cpu.sh 8 tools/dec_eval.py runs/$r/pred_fvall /workspace/scratch/pkg/single_$r.parquet base 0.35 "single_$r" &
done; wait; echo "SINGLES DONE"
