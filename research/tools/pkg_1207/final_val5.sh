# held-out guard for the five-model fusion (runs when both new single pipelines have their held-out tables)
cd /workspace/rogii/work; K=/workspace/scratch/pkg; R=/workspace/rogii/work/runs
until [ -e $R/merged/s17s_e21/val/cands_s2.parquet ] && [ -e $R/merged/s17s_e22/val/cands_s2.parquet ]; do sleep 20; done
m() { echo "$1|$R/merged/$2/val|$R/merged/$2/val/cands_s2.parquet|s2|0"; }
( m d10 s13s_d10; m d11 s15s_d11; m d12 s15s_d12; m e21 s17s_e21; m e22 s17s_e22 ) > $K/mf_g5.txt
NAME=g5 MF=$K/mf_g5.txt RULES='{"three_211":[2,1,1,0,0],"five_21111":[2,1,1,1,1],"five_11111":[1,1,1,1,1],"four_e21":[2,1,1,1,0],"four_e22":[2,1,1,0,1],"d10_e21_e22":[2,0,0,1,1],"e21_only":[0,0,0,1,0],"e22_only":[0,0,0,0,1]}' bash $K/fuse_val_many.sh
grep -h -v -i warn /workspace/rogii/work/logs/fs_g5.log | grep -E "^\[" | cut -c1-235
echo "FINAL VAL5 DONE"
