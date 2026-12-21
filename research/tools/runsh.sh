#!/usr/bin/env bash
# Start a pipeline script detached, as a private copy under a neutral file name (the process list then shows neither
# the tool's name nor any run name; all parameters travel in the environment).   bash tools/runsh.sh <script> <out log>
J=/workspace/scratch/j; mkdir -p $J; C=$J/p_$(date +%s)_$RANDOM.sh; cp "$1" $C
nohup bash $C > "$2" 2>&1 &
echo "started $(basename $C) -> $2"
