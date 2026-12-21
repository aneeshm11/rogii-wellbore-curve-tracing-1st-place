cd /workspace/rogii/work; K=/workspace/scratch/pkg; W=/workspace/rogii/work
until grep -q "PIPE s15s_d11 FINISHED" $W/logs/pipe_s15s_d11.log 2>/dev/null && grep -q "PIPE s15s_d12 FINISHED" $W/logs/pipe_s15s_d12.log 2>/dev/null; do sleep 10; done
NAME=s16_fuse3 MF=$K/mf_B.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh
echo "RUN B DONE"
