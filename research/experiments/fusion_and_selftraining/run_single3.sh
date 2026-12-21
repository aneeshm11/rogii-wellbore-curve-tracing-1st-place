cd /workspace/rogii/work; W=/workspace/rogii/work
until grep -q "SINGLE2 DONE" logs/run_single2.log; do sleep 10; done
for r in c05_st g01_noaug; do
  D=$W/runs/$r/pred_fvall
  if [ ! -e $D/cands.parquet ]; then
    for i in 0 1 2; do MIN_PROB=0.05 DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=$W/logs/sg_${r}_t$i.log bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
    MIN_PROB=0.05 DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=$W/logs/sg_${r}_t.log bash cpu.sh 2 tools/stage2.py tmerge $D 3
  fi
  FAM_SET=all DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' LOG=$W/logs/sg_$r.log bash cpu.sh 8 /workspace/scratch/pkg/s2_lab.py runs/$r/pred_fvall /workspace/scratch/pkg/single_$r.parquet base
  SUB_NDIGITS=1 MIN_PROB=0.05 LOG=$W/logs/sg_$r.log bash cpu.sh 8 tools/dec_eval.py runs/$r/pred_fvall /workspace/scratch/pkg/single_$r.parquet base 0.35 "single_$r"
done; echo "SINGLE3 DONE"
