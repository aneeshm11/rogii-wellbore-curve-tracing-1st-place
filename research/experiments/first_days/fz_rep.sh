cd /workspace/rogii/work; Z=/workspace/scratch/fz
export LOG=/workspace/rogii/work/logs/fuse_rehearsal3.log; : > $LOG
bash cpu.sh 8 tools/merge_dumps.py $Z/m_val_first/d '{"f_min":0.6,"views":[1,1],"rep":"first"}' $Z/r2_val $Z/a01_val
bash cpu.sh 8 tools/fuse_eval.py $Z/m_val_first/d '{"r2 only":[1,0],"w3:1":[3,1],"present 3:1 solo0.8":{"w":[3,1],"present":true,"solo":0.8}}' 0.3,0.35,0.4,0.45
echo FZ_REP_DONE >> $LOG
