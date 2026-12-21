cd /workspace/rogii/work; K=/workspace/scratch/pkg; W=/workspace/rogii/work
until grep -q "PIPE s20s_d10r51 FINISHED" $W/logs/pipe_s20s_d10r51_full.log 2>/dev/null && grep -q "PIPE s20s_d10r51 FINISHED" $W/logs/pipe_s20s_d10r51_full.log 2>/dev/null; do sleep 10; done
NAME=s21_fuse5r MF=$K/mf_D.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh
echo "RUN D DONE"
