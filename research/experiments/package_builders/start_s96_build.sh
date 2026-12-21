#!/usr/bin/env bash
cd /workspace/scratch/repro_tools; export QUICK_X09=1; bash launch_bo_s96.sh > /workspace/scratch/repro_run/final_s96.log 2>&1; echo "$(date -u +%H:%M:%S) BUILD S96 DONE"
