cd /workspace/rogii/work; Z=/workspace/scratch/fz; S=/workspace/scratch
export LOG=/workspace/rogii/work/logs/fuse_lineage.log; : > $LOG
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $S/floor_0.05 $S/floor_0.05/cands_s2.parquet s2 $Z/c01_val 0.02 &
bash cpu.sh 8 tools/rescore_dump.py $S/early_c02st $S/early_c02st/cands_s2.parquet s2 $Z/c02_val 0.02 &
bash cpu.sh 8 tools/rescore_dump.py $S/early_c03f $S/early_c03f/cands_s2.parquet s2 $Z/c03_val 0.02 &
bash cpu.sh 8 tools/rescore_dump.py $S/early_c04 $S/early_c04/cands_s2.parquet s2 $Z/c04_val 0.02 &
wait
bash cpu.sh 8 tools/merge_dumps.py $Z/m_lin/d '{"f_min":0.6,"views":[1,1,1],"rep":"first"}' $Z/r2_val $Z/c01_val $Z/c02_val
bash cpu.sh 8 tools/fuse_eval.py $Z/m_lin/d '{"r2 only":[1,0,0],"3:1:1":[3,1,1],"2:1:1":[2,1,1],"3:1:0":[3,1,0],"3:0:1":[3,0,1]}' 0.3,0.35,0.4,0.45
# the two members of route 2 fused AFTER their own second stages (instead of one second stage on the raw-score merge)
bash cpu.sh 8 tools/merge_dumps.py $Z/m_34/d '{"f_min":0.6,"views":[1,1],"rep":"first"}' $Z/c04_val $Z/c03_val
bash cpu.sh 8 tools/fuse_eval.py $Z/m_34/d '{"c04 only":[1,0],"1:1":[1,1],"3:2":[3,2]}' 0.3,0.35,0.4,0.45
echo FZ3_DONE >> $LOG
