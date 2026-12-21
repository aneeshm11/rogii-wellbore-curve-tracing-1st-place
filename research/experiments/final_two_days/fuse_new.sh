#!/usr/bin/env bash
# old and new keep/drop scores of the same six members, fused and scored on the held-out wells at several thresholds
K=/workspace/scratch/pkg; cd /workspace/rogii/work
NAME=n6_old MF=$K/mf_n6_old.txt TAU=0.3,0.35,0.4,0.45,0.5 ONLYVAL=1 bash $K/fuse_final.sh &
sleep 2
NAME=n6_new MF=$K/mf_n6_new.txt TAU=0.3,0.35,0.4,0.45,0.5 ONLYVAL=1 bash $K/fuse_final.sh & wait
echo "$(date -u +%H:%M:%S) FUSE NEW DONE"
