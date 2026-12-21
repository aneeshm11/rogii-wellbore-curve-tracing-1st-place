cd /workspace/rogii/work; R=/workspace/rogii/work/runs; Z=/workspace/scratch/lc; mkdir -p $Z
export LOG=/workspace/rogii/work/logs/lc_a01.log; : > $LOG
P='{"n_estimators":900,"num_leaves":31,"min_child_samples":60}'
for fr in 0.12 0.25 0.5 1.0; do
  S2_SUB=$fr bash cpu.sh 8 tools/stage2.py fit $R/a01r_s1024/pred_e12tr $Z/m_$fr.txt - "$P"
  bash cpu.sh 8 tools/stage2.py apply $R/a01r_s1024/pred_e12vall $Z/m_$fr.txt cands_lc_$fr.parquet
  bash cpu.sh 8 tools/dec_eval.py $R/a01r_s1024/pred_e12vall $R/a01r_s1024/pred_e12vall/cands_lc_$fr.parquet s2 0.3,0.35,0.4 lc_a01_$fr
done
echo LC_DONE >> $LOG
