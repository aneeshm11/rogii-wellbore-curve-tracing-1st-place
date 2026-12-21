# wait until a marker line appears in a log, then run a queued arm.  env: WAITLOG, WAITFOR, then the env of tools/ft_arm.sh
until grep -q "$WAITFOR" "$WAITLOG" 2>/dev/null; do sleep 15; done; sleep 20
exec bash /workspace/rogii/work/tools/ft_arm.sh
