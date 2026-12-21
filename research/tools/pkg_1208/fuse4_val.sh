# held-out: late fusion of submission 9's pipeline (geometry) with the single pipelines of c05_st and c04_st and the new pair (c10_long, c11_st)
cd /workspace/rogii/work; W=/workspace/rogii/work; R=$W/runs
Z=/workspace/scratch/fs/f4_val; rm -rf $Z; mkdir -p $Z; export LOG=$W/logs/fs_f4.log; : > $LOG
O=$R/merged/s06m2_c03_c04/val; N=$R/merged/s12m_c10_c11/val
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $O $O/cands_s2.parquet s2 $Z/val_0 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c05_st/pred_fvall /workspace/scratch/pkg/single_c05_st.parquet base $Z/val_1 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c04_st/pred_fvall /workspace/scratch/pkg/single_c04_st.parquet base $Z/val_2 0.02 & wait
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $N $N/cands_s2.parquet s2 $Z/val_3 0.02
bash cpu.sh 8 tools/merge_dumps.py $Z/m4/d '{"f_min":0.6,"views":[1,1,1,1],"rep":"first"}' $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3
SUB_NDIGITS=1 bash cpu.sh 8 tools/fuse_eval.py $Z/m4/d '{"prod":[1,0,0,0],"g2110":[2,1,1,0],"g2111":[2,1,1,1],"g2112":[2,1,1,2],"g1111":[1,1,1,1],"g3111":[3,1,1,1]}' 0.35,0.4
echo "F4 DONE" >> $LOG
