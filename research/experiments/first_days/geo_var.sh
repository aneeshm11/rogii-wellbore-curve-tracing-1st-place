cd /workspace/rogii/work; R=/workspace/rogii/work/runs; G=/workspace/scratch/geo; mkdir -p $G
export LOG=/workspace/rogii/work/logs/geo_var.log; : > $LOG
M=$R/merged/s06m2_c03_c04/val
for g in union union_p inter_p union_inter; do
  MIN_PROB=0.05 bash cpu.sh 8 tools/merge_dumps.py $G/$g "{\"f_min\":0.6,\"views\":[1,1],\"geo\":\"$g\"}" $R/c03_long/pred_fvall $R/c04_st/pred_fvall
done
for g in union union_p inter_p union_inter; do
  bash cpu.sh 8 tools/dec_eval.py $G/$g $M/cands_s2.parquet s2 0.35 geo_$g &
done; wait
echo GEO_DONE >> $LOG
