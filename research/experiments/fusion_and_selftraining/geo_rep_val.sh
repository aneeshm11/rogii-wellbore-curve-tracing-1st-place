# held-out: the six-member fusion with the geometry of a different first member / of the most confident member
cd /workspace/rogii/work; W=/workspace/rogii/work; Z=/workspace/scratch/fs/v8
export LOG=$W/logs/fs_georep.log; : > $LOG; export SUB_NDIGITS=1 FAM_SET=all
until grep -q "GEOMEAN DONE" $W/logs/fs_geomean.log; do sleep 10; done
V='[1,1,1,1,1,1]'
# member order in v8: 0 prod(c03 geometry) 1 c04s 2 newpair(c10 geometry) 3 c10s 4 c11s 5 c05s
bash cpu.sh 8 tools/merge_dumps.py $Z/mr_c04/d "{\"f_min\":0.6,\"views\":$V,\"rep\":\"first\"}" $Z/val_1 $Z/val_0 $Z/val_2 $Z/val_3 $Z/val_4 $Z/val_5 &
bash cpu.sh 8 tools/merge_dumps.py $Z/mr_c10/d "{\"f_min\":0.6,\"views\":$V,\"rep\":\"first\"}" $Z/val_3 $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_4 $Z/val_5 &
bash cpu.sh 8 tools/merge_dumps.py $Z/mr_c11/d "{\"f_min\":0.6,\"views\":$V,\"rep\":\"first\"}" $Z/val_4 $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3 $Z/val_5 & wait
bash cpu.sh 8 tools/merge_dumps.py $Z/mr_c05/d "{\"f_min\":0.6,\"views\":$V,\"rep\":\"first\"}" $Z/val_5 $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3 $Z/val_4 &
bash cpu.sh 8 tools/merge_dumps.py $Z/mr_conf/d "{\"f_min\":0.6,\"views\":$V,\"rep\":\"conf\"}" $Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3 $Z/val_4 $Z/val_5 & wait
bash cpu.sh 8 tools/fuse_eval.py $Z/mr_c04/d '{"rep_c04":[1,2,1,1,1,1]}' 0.35 &
bash cpu.sh 8 tools/fuse_eval.py $Z/mr_c10/d '{"rep_c10":[1,2,1,1,1,1]}' 0.35 &
bash cpu.sh 8 tools/fuse_eval.py $Z/mr_c11/d '{"rep_c11":[1,2,1,1,1,1]}' 0.35 & wait
bash cpu.sh 8 tools/fuse_eval.py $Z/mr_c05/d '{"rep_c05":[1,2,1,1,1,1]}' 0.35 &
bash cpu.sh 8 tools/fuse_eval.py $Z/mr_conf/d '{"rep_conf":[2,1,1,1,1,1]}' 0.35 & wait
echo "GEOREP DONE" >> $LOG
