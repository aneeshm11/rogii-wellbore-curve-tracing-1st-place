# wait for a marker line in a log, then continue a paused run (tools/chain_cont.sh).  env: WAITLOG, WAITFOR + env of chain_cont.sh
until grep -q "$WAITFOR" "$WAITLOG" 2>/dev/null; do sleep 15; done; sleep 20
exec bash /workspace/rogii/work/tools/chain_cont.sh
