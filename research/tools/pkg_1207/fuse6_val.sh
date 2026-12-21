# held-out: late fusion of six lineage pipelines (submission 9's geometry first): do singles of pair members add, where does it saturate
cd /workspace/rogii/work; W=/workspace/rogii/work; R=$W/runs; K=/workspace/scratch/pkg
Z=/workspace/scratch/fs/f6_val; rm -rf $Z; mkdir -p $Z; export LOG=$W/logs/fs_f6.log; : > $LOG
O=$R/merged/s06m2_c03_c04/val; N=$R/merged/s12m_c10_c11/val
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $O $O/cands_s2.parquet s2 $Z/val_0 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c05_st/pred_fvall $K/single_c05_st.parquet base $Z/val_1 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c04_st/pred_fvall $K/single_c04_st.parquet base $Z/val_2 0.02 & wait
MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $N $N/cands_s2.parquet s2 $Z/val_3 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c11_st/pred_fvall $K/single_c11_st.parquet base $Z/val_4 0.02 &
MIN_PROB=0.05 bash cpu.sh 8 tools/rescore_dump.py $R/c10_long/pred_fvall $K/single_c10_long.parquet base $Z/val_5 0.02 & wait
bash cpu.sh 8 tools/merge_dumps.py $Z/m6/d '{"f_min":0.6,"views":[1,1,1,1,1,1],"rep":"first"}' $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3 $Z/val_4 $Z/val_5
SUB_NDIGITS=1 bash cpu.sh 8 tools/fuse_eval.py $Z/m6/d '{"prod":[1,0,0,0,0,0],"k211100":[2,1,1,1,0,0],"k211110":[2,1,1,1,1,0],"k211111":[2,1,1,1,1,1],"k111111":[1,1,1,1,1,1],"k201110":[2,0,1,1,1,0],"k201111":[2,0,1,1,1,1]}' 0.35,0.4
echo "F6 DONE" >> $LOG
