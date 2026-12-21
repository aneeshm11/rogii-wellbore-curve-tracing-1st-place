cd /workspace/rogii/work; K=/workspace/scratch/pkg; W=/workspace/rogii/work
until grep -q "RUN D DONE" $W/logs/run_D.log 2>/dev/null; do sleep 10; done
NAME=s22_fuse5rh MF=$K/mf_E.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh
echo "RUN E DONE"
