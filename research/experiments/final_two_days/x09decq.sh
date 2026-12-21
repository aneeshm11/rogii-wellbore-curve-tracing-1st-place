#!/usr/bin/env bash
# queue of decode settings on the 1,499 unseen wells, three at a time
X=/workspace/scratch/fx; until grep -q "X9KP DONE" $X/x9kp.out; do sleep 5; done
n=0; while IFS='|' read -r t s; do bash $X/x09dec.sh "$t" "$s" 0 & n=$((n+1)); sleep 2; [ $((n % 3)) -eq 0 ] && wait; done <<'Q'
d_gap4|{"dec":{"max_gap":4}}
d_gap16|{"dec":{"max_gap":16}}
d_jump512|{"dec":{"max_jump":512.0}}
d_wide2|{"dec":{"wide":2.0}}
d_wide4|{"dec":{"wide":4.0}}
d_sx0|{"dec":{"sx":0.0}}
d_sx10|{"dec":{"sx":-1.0}}
d_sy14|{"dec":{"sy":1.4}}
d_sym6|{"dec":{"sy":-0.6}}
d_simp4|{"dec":{"simplify":0.4}}
d_simp12|{"dec":{"simplify":1.25}}
d_tau40|{"dec":{"tau":0.4}}
Q
wait; echo "$(date -u +%H:%M:%S) DECQ DONE"
