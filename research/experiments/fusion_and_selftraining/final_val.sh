# held-out fusions among the long self-training models (run when both single pipelines have their held-out tables)
cd /workspace/rogii/work; K=/workspace/scratch/pkg; R=/workspace/rogii/work/runs
until [ -e $R/merged/s15s_d11/val/cands_s2.parquet ] && [ -e $R/merged/s15s_d12/val/cands_s2.parquet ]; do sleep 15; done
m() { echo "$1|$R/merged/$2/val|$R/merged/$2/val/cands_s2.parquet|s2|0"; }
( m d12 s15s_d12; m d10 s13s_d10; m d11 s15s_d11 ) > $K/mf_fa.txt
( m d11 s15s_d11; m d10 s13s_d10; m d12 s15s_d12 ) > $K/mf_fb.txt
( m d10 s13s_d10; m d12 s15s_d12; m d11 s15s_d11 ) > $K/mf_fc.txt
NAME=fa MF=$K/mf_fa.txt RULES='{"d12first_d12":[1,0,0],"d12first_d12d10":[1,1,0],"d12first_d12d11":[1,0,1],"d12first_all":[1,1,1],"d12first_all211":[2,1,1]}' bash $K/fuse_val_many.sh &
NAME=fb MF=$K/mf_fb.txt RULES='{"d11first_d11":[1,0,0],"d11first_d11d10":[1,1,0],"d11first_all":[1,1,1],"d11first_all211":[2,1,1]}' bash $K/fuse_val_many.sh &
NAME=fc MF=$K/mf_fc.txt RULES='{"d10first_d10":[1,0,0],"d10first_all":[1,1,1],"d10first_all211":[2,1,1]}' bash $K/fuse_val_many.sh &
wait
grep -h -v -i warn /workspace/rogii/work/logs/fs_fa.log /workspace/rogii/work/logs/fs_fb.log /workspace/rogii/work/logs/fs_fc.log | grep -E "^\[" | cut -c1-230
echo "FINAL VAL DONE"
