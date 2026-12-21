# Safety valve for the last submission of the day: if the long continuation is still training at the deadline, ask it
# to stop (it saves last.pt; the learning rate is already near zero there). Environment: RUN (run folder), HHMM (UTC)
until [ -e "$RUN/train.log" ]; do sleep 30; done
while ! grep -q -E "=== done at step|EXCEPTION" "$RUN/train.log"; do
  if [ "$(date -u +%H%M)" -ge "$HHMM" ] && [ "$(date -u +%H)" -ge 12 ]; then touch "$RUN/STOP"; echo "$(date -u +%H:%M:%S) deadline: asked $(basename $RUN) to stop at $(grep ' step ' $RUN/train.log | tail -1 | cut -c10-30)"; break; fi
  sleep 30
done
