# held-out: late fusion of submission 9's pipeline with the single-model pipelines of the two self-trained twins
cd /workspace/rogii/work; W=/workspace/rogii/work; R=$W/runs
Z=/workspace/scratch/fs/twins_val; rm -rf $Z; mkdir -p $Z; export LOG=$W/logs/fs_twins.log; : > $LOG
O=$R/merged/s06m2_c03_c04/val
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $O $O/cands_s2.parquet s2 $Z/val_0 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c05_st/pred_fvall /workspace/scratch/pkg/single_c05_st.parquet base $Z/val_1 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c04_st/pred_fvall /workspace/scratch/pkg/single_c04_st.parquet base $Z/val_2 0.02 & wait
bash cpu.sh 8 tools/merge_dumps.py $Z/mval/d '{"f_min":0.6,"views":[1,1,1],"rep":"first"}' $Z/val_0 $Z/val_1 $Z/val_2
SUB_NDIGITS=1 bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d '{"prod":[1,0,0],"p+c05 2:1":[2,1,0],"p+c05 1:1":[1,1,0],"p+c05+c04 2:1:1":[2,1,1],"c05 alone":[0,1,0]}' 0.3,0.35,0.4
echo "TWINS DONE" >> $LOG
