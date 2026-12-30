#!/usr/bin/env bash
# Run all project and issue-specific unit suites in an isolated CPU process.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
: "${RUN:?set the rt6check directory first}"
: "${V2P:?select the motion-gen interpreter}"
cd "$repo"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
export D="$RUN/unit" TMPDIR="$RUN/unit/tmp" MPLCONFIGDIR="$RUN/unit/tmp/mpl"
mkdir -p "$MPLCONFIGDIR"
cp diagnostics/issue13/round2/code/*.py "$D/"
log=$(mktemp "$RUN/logs/unit.XXXXXX")
{
"$V2P" -Bu - <<'PY'
import importlib.util,sys,os,unittest,pathlib
if not importlib.util.find_spec('cv2'):
    extra=os.getenv('CV2_SITE')
    if extra:
        sys.path.append(extra)
suite=unittest.defaultTestLoader.discover('tests')
r=unittest.TextTestRunner(verbosity=2).run(suite)
assert r.wasSuccessful() and not r.skipped and r.testsRun>0
PY
"$V2P" -Bu -m unittest discover -v -s "$D" -p 'test_*.py'
"$V2P" -Bu "$D/arm6_run.py" test
"$V2P" -Bu -m unittest discover -v -s "$here" -p 'test_*.py'
} >"$log" 2>&1
cat "$log"
"$V2P" -Bu - "$log" <<'PY'
from pathlib import Path
from collections import Counter
import csv, hashlib, json, os, re, sys
data=Path(sys.argv[1]).read_text()
dest=Path(os.environ["RUN"])/"evidence"
src=data.splitlines()
rows=[]
suites=["repository","round2","acceptance"]
batches=[]
pending=None
for line in src:
    if line.startswith("test_") and " ... " in line:
        assert pending is None
        pending=line.split(" ... ",1)[0]
    if line.startswith("Ran "):
        count=int(line.split()[1])
        batches.append(count)
        assert len(rows)==sum(batches)
    if line=="ok" or line.endswith(" ... ok"):
        assert pending is not None
        rows.append([suites[len(batches)],pending,"ok"])
        pending=None
assert pending is None and batches==[332,11,9] and src.count("OK")==3
assert all(re.fullmatch(r"[\w.]+ \([\w.]+\)", r[1]) for r in rows)
assert "Arm6: checked six joints" in data
target=dest/"tests.csv"
with target.open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["suite","test","result"])
    w.writerows(rows)
summary=dict(run=sum(batches),passed=len(rows),skipped=0,arm6_guard=True,
             suites=Counter(r[0] for r in rows),tests_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
(dest/"units.json").write_text(json.dumps(summary,indent=2)+"\n")
PY
echo UNIT_CHECKS_PASS
