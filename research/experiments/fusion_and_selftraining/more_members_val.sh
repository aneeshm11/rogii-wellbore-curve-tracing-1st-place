# held-out side of extra fusion members that need no GPU: c03_long as a single pipeline and two cross pairs
cd /workspace/rogii/work; W=/workspace/rogii/work; K=/workspace/scratch/pkg
say() { echo "$(date -u +%H:%M:%S) $*"; }
PN=chk_c10_c04 MEMBERS="c10_long c04_st" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk_c10_c04.log 2>&1 &
PN=chk_c03_c11 MEMBERS="c03_long c11_st" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk_c03_c11.log 2>&1 &
PN=chk1_c03 MEMBERS="c03_long" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk1_c03.log 2>&1 &
wait
for p in chk_c10_c04 chk_c03_c11 chk1_c03; do say "$p: $(grep -h 'tau=0.35\]' $W/logs/pg_${p}_cv.log | cut -c1-120)"; done
say "MORE MEMBERS VAL DONE"
