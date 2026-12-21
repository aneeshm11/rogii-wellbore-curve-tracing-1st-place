#!/usr/bin/env bash
X=/workspace/scratch/fx; for q in "x9k_base - 0" "x9k_cv20 strip_x09cv 0.2" "x9k_cv12 strip_x09cv 0.12"; do set -- $q; D=$2; [ "$D" = "-" ] && D=""; bash $X/x09split.sh $1 "$D" $3 6 & sleep 1; done; wait; echo "$(date -u +%H:%M:%S) X9K DONE"
