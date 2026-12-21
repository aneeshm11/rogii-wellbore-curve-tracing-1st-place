# held-out side of three more candidate members (single pipelines of the scale / rendering / piloted fine-tunes of c03_long)
cd /workspace/rogii/work; W=/workspace/rogii/work; K=/workspace/scratch/pkg
say() { echo "$(date -u +%H:%M:%S) $*"; }
until grep -q "MORE MEMBERS VAL DONE" $W/logs/more_members_val.log; do sleep 10; done
PN=chk1_c07 MEMBERS="c07_sc" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk1_c07.log 2>&1 &
PN=chk1_c08 MEMBERS="c08_scbw" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk1_c08.log 2>&1 &
wait
PN=chk1_c06 MEMBERS="c06_mp" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk1_c06.log 2>&1 &
PN=chk1_g01 MEMBERS="g01_noaug" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_chk1_g01.log 2>&1 &
wait
for p in chk1_c07 chk1_c08 chk1_c06 chk1_g01; do say "$p: $(grep -h 'tau=0.35\]' $W/logs/pg_${p}_cv.log | cut -c1-120)"; done
say "MORE MEMBERS VAL2 DONE"
