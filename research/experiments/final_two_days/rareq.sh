#!/usr/bin/env bash
X=/workspace/scratch/fx
(bash $X/x09dec.sh d_tau30 '{"dec":{"tau":0.3}}' 0; bash $X/x09dec.sh d_tau15 '{"dec":{"tau":0.15}}' 0) & sleep 2; bash $X/x09dec.sh d_tau25 '{"dec":{"tau":0.25}}' 0 & sleep 2; bash $X/x09dec.sh d_tau20 '{"dec":{"tau":0.2}}' 0 & wait; echo "$(date -u +%H:%M:%S) RAREQ DONE"
