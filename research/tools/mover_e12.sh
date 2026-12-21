# moves finished dumps of the reverse-order test job into the forward job's folder; stops the reverse job at the end
R=/workspace/rogii/work/runs/a01r_s1024; A=$R/pred_e12test; B=$R/pred_e12testR; N=1000
mkdir -p $A
sweep() { for f in $B/*.npz; do [ -e "$f" ] || continue; case "$f" in *.part.npz) continue;; esac; b=$(basename "$f"); [ -e "$A/$b" ] || mv -n "$f" "$A/$b"; done; }
while true; do
  sweep
  have=$(ls $A | grep -v '\.part\.npz$' | grep -c '\.npz$')
  if [ -e $A/DONE ] || [ $((N - have)) -le 12 ]; then touch $B/STOP; echo "$(date -u +%H:%M:%S) stopping the reverse job: $have dumps present"; break; fi
  [ -e $B/DONE ] && break
  sleep 15
done
sleep 45; sweep
echo "$(date -u +%H:%M:%S) mover finished: $(ls $A | grep -v '\.part\.npz$' | grep -c '\.npz$') dumps"
