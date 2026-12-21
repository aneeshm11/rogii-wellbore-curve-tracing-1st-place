#!/usr/bin/env bash
X=/workspace/scratch/fx
bash $X/x09dec.sh s_n05 '{"dec":{"sweep_pad":-0.5}}' 0 & sleep 2; bash $X/x09dec.sh s_n10 '{"dec":{"sweep_pad":-1.0}}' 0 & sleep 2; bash $X/x09dec.sh s_n15 '{"dec":{"sweep_pad":-1.5}}' 0 & wait
bash $X/x09dec.sh s_n20 '{"dec":{"sweep_pad":-2.0}}' 0 & sleep 2; bash $X/x09dec.sh s_n30 '{"dec":{"sweep_pad":-3.0}}' 0 & wait; echo "$(date -u +%H:%M:%S) PADN9 DONE"
