# held-out guard for today's last two submissions: the five members of submission 14 plus the hard-well model g31
cd /workspace/rogii/work; K=/workspace/scratch/pkg; R=/workspace/rogii/work/runs
m() { echo "$1|$R/merged/$2/val|$R/merged/$2/val/$3|s2|0"; }
( m d10F s20s_d10r53f cands_s2h.parquet; m d11 s15s_d11 cands_s2.parquet; m d12 s15s_d12 cands_s2.parquet; m e21 s17s_e21 cands_s2.parquet; m e22 s17s_e22 cands_s2.parquet; m g31 s19s_g31 cands_s2.parquet ) > $K/mf_g6.txt
NAME=g6 MF=$K/mf_g6.txt RULES='{"s14":[2,1,1,1,1,0],"swap":[2,1,1,0,1,1],"six":[2,1,1,1,1,1],"heavy":[2,1,1,0,1,2],"g31_first_geom":[0,0,0,0,0,1]}' bash $K/fuse_val_many.sh
grep -h -v -i warn /workspace/rogii/work/logs/fs_g6.log | grep -E "^\[" | cut -c1-235
echo "FINAL VAL6 DONE"
