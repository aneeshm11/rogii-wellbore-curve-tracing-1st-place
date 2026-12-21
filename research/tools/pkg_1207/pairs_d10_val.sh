cd /workspace/rogii/work; W=/workspace/rogii/work; K=/workspace/scratch/pkg
PN=chk_d10_c04 MEMBERS="d10_cst c04_st" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk_d10_c04.log 2>&1 &
PN=chk_d10_c11 MEMBERS="d10_cst c11_st" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk_d10_c11.log 2>&1 &
PN=chk_c03_d10 MEMBERS="c03_long d10_cst" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk_c03_d10.log 2>&1 &
wait
for p in chk_d10_c04 chk_d10_c11 chk_c03_d10; do echo "$(date -u +%H:%M:%S) $p: $(grep -h 'tau=0.35\]' $W/logs/pg_${p}_cv.log | cut -c1-120)"; done
echo "PAIRS D10 DONE"
