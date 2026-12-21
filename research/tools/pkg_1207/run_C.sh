cd /workspace/rogii/work; K=/workspace/scratch/pkg; W=/workspace/rogii/work
until grep -q "PIPE s17s_e21 FINISHED" $W/logs/pipe_s17s_e21.log 2>/dev/null && grep -q "PIPE s17s_e22 FINISHED" $W/logs/pipe_s17s_e22.log 2>/dev/null; do sleep 10; done
NAME=s17_fuse5 MF=$K/mf_C.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh
echo "RUN C DONE"
