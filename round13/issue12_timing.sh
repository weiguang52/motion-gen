#!/usr/bin/env bash
# Matched 80 cold / 80 hot HTTP pairs on the same offline GPU as the candidate.
# Source the archived R14 environment, then supply a fresh tag and code version.
set -euo pipefail
umask 077
: "${K14:?source the private R14 environment first}"
cd "$(dirname "$0")/.."
test "$(git branch --show-current)" = exp/issue12-standing-lower-body
[[ "$1" =~ ^[a-zA-Z0-9_]+$ && "$2" =~ ^(frozen|candidate)$ ]]
exec 9>"$O/.issue12_gpu0.lock"
flock -n 9
test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 19200
export K13="$O/round13_issue12_$1" CUDA_VISIBLE_DEVICES=0 R8_FUSE=1
mkdir "$K13"
mkdir "$K13/tmp"
export TMPDIR="$K13/tmp" MPLCONFIGDIR="$K13/tmp/mpl"
export M=$PWD
if [[ "$2" = frozen ]]; then
    export M="$K13/tmp/ref"
    mkdir "$M"
    git archive c77c2a39f81efa7268caf18a783f95c94760f3d7 round{1,3,4,5,6,7,8,9,10,11,12,13,14} serve | tar -x -C "$M"
    # verify_archive calls git -C <worker root> ls-tree on an immutable commit.
    # Resolve paths from this snapshot's root, never the enclosing outputs/ tree.
    export GIT_DIR="$(git rev-parse --absolute-git-dir)" GIT_WORK_TREE="$M"
    export GIT_OPTIONAL_LOCKS=0
fi
test -e "$M/round13/entry.py"
"$V2P" -Bu - "$2" <<'PY'
import os, sys, json, runpy
from pathlib import Path
top = Path(os.environ["M"])
sys.path.insert(0, str(top))
import numpy as np
from round1.codec import check, sha256
from round3.protocol import write
from round5.loopback import benchmark, verify_archive
from round12.histories import read
from round12.plan import load
from round13.audit import identity_for
from round13.client import capture, setup
from round13.paths import root
from round13 import route, field

check(Path(route.__file__).parent == Path(field.__file__).parent == top/"round13", "wrong worker")
role = "r13_20261213"
dest = root()
src = Path(os.environ["ORIG"])/"code"
identity = identity_for(role)
check(identity["slots"] == 200 and verify_archive(src) == identity["archived"], "archive changed")
past = {k: {"hy": v} for k, v in read()[1].items()}
past.update(P01=past["S01"], P11=past["S02"])
def control(client, url, send, variant, inputs, out):
    protocol = runpy.run_path("round13/issue12.py")
    starts = protocol["natural"]()[1]
    rows = protocol["design"]()
    write(out/"design.json", rows)
    conn = (client, url, send)
    capture(conn, variant, out, rows, starts, identity, step=16)
    if sys.argv[1] == "candidate":
        # Isolate just wording. Keep duration, prefix, seed and controller fixed.
        from round13.issue12_metrics import values, evidence
        from round12.audit import motion
        from round7.sole import Sole, template
        from round3.protocol import load_json
        alternate = protocol["EXTRA"]
        paired = [dict(r, text=alternate[r["action"]]) for r in rows if r["action"] in alternate]
        folder = out/"wording"
        folder.mkdir()
        write(folder/"design.json", paired)
        capture(conn, variant, folder, paired, starts, identity, step=16)
        sole = Sole(template()).eval()
        records = {}
        for path, cases in ((out, rows), (folder, paired)):
            book = load_json(path/"responses.json")["rows"]
            for row in cases:
                key, cid = row["action"], row["case_id"]
                if key not in alternate:
                    continue
                m = book[cid]
                check(m["route"]["direction"] == 3 and m["meta"]["seed"] == row["seed"], "routing")
                d = values(motion(path, cid, m), m["meta"], sole)
                rec = dict(text=row["text"], history=m["input"], seed=row["seed"], action=key,
                           n=row["n"], proxy=bool(evidence(key, d)), safe=d["safe"])
                records.setdefault(cid, []).append(rec)
        check(len(records) == 36 and all(a["history"] == b["history"] and a["seed"] == b["seed"]
              and a["n"] == b["n"] == 90 for a, b in records.values()), "unpaired wording")
        write(folder/"pairs.json", records)


entries = benchmark(role, dest, load()["traffic"], past, src, True,
                    entry=top/"round13/entry.py", scratch=setup(src), replay=control)
check(len(entries) == 160 and all(x["meta"]["adapter"] == identity["adapter"] for x in entries), "bad run")
stats = {str(n)+suffix: np.percentile([x["ms"] for x in entries if x["hit"] == hot
                                       and (not n or x["frames"] == n)], [50, 95]).tolist()
         for n in (0, 90, 180) for suffix, hot in (("_hot", True), ("_cold", False))}
write(dest/"summary.json", dict(code=sys.argv[1], identity=identity, stats=stats, source=sha256(dest/"timing.jsonl")))
print("COMPLETE", sys.argv[1], json.dumps(stats))
PY
