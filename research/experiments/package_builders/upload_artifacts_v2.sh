#!/usr/bin/env bash
# 12-19: the 12-15 artifacts dataset (55k small files, zipped directories) never became available on Kaggle (403 after 4 days).
# Re-upload as a few large files: models / dumps / bundle / pseudo as four plain tar archives.
set -uo pipefail
export KAGGLE_CONFIG_DIR=/workspace TMPDIR=/workspace/scratch/kaggle_upload_tmp
K=/workspace/env/bin/kaggle; PY=/workspace/env/bin/python
S=/workspace/rogii/repro/upload/rogii-curve-artifacts; D=/workspace/rogii/repro/upload2/rogii-curve-artifacts-v2
mkdir -p $D $TMPDIR
echo "$(date -u '+%H:%M:%S') packing"
for d in models dumps bundle pseudo; do
  [ -s $D/$d.tar ] || ionice -c3 nice -n19 tar -C $S -cf $D/$d.tar $d
  echo "$(date -u '+%H:%M:%S') $d.tar $(du -h --apparent-size $D/$d.tar | cut -f1) files $(tar -tf $D/$d.tar | grep -vc '/$')"
done
$PY -I - <<'PY'
import json
u = json.load(open("/workspace/kaggle.json"))["username"]
json.dump({"title": "ROGII curve tracing: model artifacts v2", "id": f"{u}/rogii-curve-artifacts-v2", "licenses": [{"name": "other"}]},
          open("/workspace/rogii/repro/upload2/rogii-curve-artifacts-v2/dataset-metadata.json", "w"), indent=1)
PY
cat > $D/README.md <<'MD'
Artifacts of the ROGII curve tracing pipeline (private). models.tar: 21 checkpoints {ema, cfg, step}. dumps.tar, bundle.tar,
pseudo.tar: extract all four into one folder (tar -xf models.tar etc.) and point RG_WORK's artifact paths at it,
as described in the README of the code datasets. Derived from competition data: not for redistribution.
MD
echo "$(date -u '+%H:%M:%S') start upload ($(du -sh --apparent-size $D | cut -f1), $(find $D -type f | wc -l) files)"
ionice -c3 nice -n19 $K datasets create -p $D -r skip -q
echo "$(date -u '+%H:%M:%S') exit $? for rogii-curve-artifacts-v2"
for i in $(seq 1 40); do s=$(timeout 60 $K datasets status KAGGLE_USER/rogii-curve-artifacts-v2 2>&1 | head -1 | cut -c1-60); echo "$(date -u '+%H:%M:%S') status: $s"; [ "$s" = "ready" ] && break; sleep 180; done
echo "$(date -u '+%H:%M:%S') UPLOAD V2 DONE"
