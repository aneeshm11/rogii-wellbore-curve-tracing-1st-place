#!/usr/bin/env bash
# stoptree.sh <pid of my wrapper>  : stops that process and all its descendants (only processes of this user), prints what was stopped
P=$1; [ "$(ps -o user= -p $P | cut -c1-6)" = "$(id -un | cut -c1-6)" ] || { echo "not mine: $P"; exit 1; }
A=""; Q="$P"; while [ -n "$(echo $Q)" ]; do A="$A $Q"; N=""; for p in $Q; do N="$N $(pgrep -P $p | tr '\n' ' ')"; done; Q=$N; done
echo "stopping $(echo $A | wc -w) processes: $(ps -o args= -p $P | cut -c1-90)"; kill $A 2>/dev/null; sleep 2; L=0; for p in $A; do ps -p $p > /dev/null && L=$((L+1)); done; echo "left: $L"
