#!/usr/bin/env bash
X=/workspace/scratch/fx
bash $X/x09dec2.sh e_j256 '{}' 8.5 & sleep 2; bash $X/x09dec2.sh e_j512 '{"dec":{"max_jump":512.0}}' 8.5 & sleep 2; bash $X/x09dec2.sh e_j128 '{"dec":{"max_jump":128.0}}' 8.5 & wait; echo "$(date -u +%H:%M:%S) JOINQ DONE"
