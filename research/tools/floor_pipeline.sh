# CPU: the single-model pipeline on a dump read with a floor on the class score (MIN_PROB): symlinked views of the dump
# folders (the candidate tables live next to the dumps, so every floor needs its own folder).
# Environment: PN, PV, PT, PX (source dump folders), F (floor), optional ENDS
W=/workspace/rogii/work; D=$W/runs/floor/$PN; mkdir -p $D; cd $W
lnk() { until [ -e "$1/DONE" ]; do sleep 15; done; mkdir -p $D/$2; for f in "$1"/*.npz; do ln -sf "$f" $D/$2/$(basename "$f"); done; touch $D/$2/DONE; }
lnk "$PV" val & lnk "$PT" test & lnk "$PX" tr &
PN=$PN PV=$D/val PT=$D/test PX=$D/tr MIN_PROB=$F bash "$(SP=/workspace/scratch/j/sp_$$_$RANDOM.sh; cp tools/sub_pipeline.sh $SP; echo $SP)"
