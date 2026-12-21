# held-out: the six-member fusion with row-wise consensus geometry instead of the first member's geometry
cd /workspace/rogii/work; W=/workspace/rogii/work; Z=/workspace/scratch/fs/v8
export LOG=$W/logs/fs_geomean.log; : > $LOG; export SUB_NDIGITS=1 FAM_SET=all
D="$Z/val_0 $Z/val_1 $Z/val_2 $Z/val_3 $Z/val_4 $Z/val_5"
bash cpu.sh 8 tools/merge_dumps.py $Z/mgeo3/d '{"f_min":0.6,"views":[1,1,1,1,1,1],"rep":"first","geo":"mean","geo_tol":3.0}' $D &
bash cpu.sh 8 tools/merge_dumps.py $Z/mgeo1/d '{"f_min":0.6,"views":[1,1,1,1,1,1],"rep":"first","geo":"mean","geo_tol":1.5}' $D & wait
bash cpu.sh 8 tools/fuse_eval.py $Z/mgeo3/d '{"geo_mean_tol3":[2,1,1,1,1,1]}' 0.35 &
bash cpu.sh 8 tools/fuse_eval.py $Z/mgeo1/d '{"geo_mean_tol15":[2,1,1,1,1,1]}' 0.35 & wait
echo "GEOMEAN DONE" >> $LOG
