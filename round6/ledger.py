"""Read-only provenance and numerical audit of the two trained 4k heads."""
from collections import Counter
import hashlib
import json

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from .config import output, SEEDS, STEPS, PARENT
from .train import SLOTS, source


def inspect(seed, rows):
    d = output()/str(seed)
    log = d/"steps.jsonl"
    meta = load_json(d/"verified.json")
    pre = load_json(d/"preflight.json")
    check(meta["steps"]==STEPS and meta["parent"]==PARENT and meta["seed"]==seed
          and meta["reload_exact"] and meta["recipe"]==source() and meta["log"]==sha256(log)
          and meta["sha256"]==sha256(d/"contact_4000.npz") and pre["updates"]==0
          and all(meta[k]==v for k,v in pre["config"].items()),"inconsistent training evidence")
    seen = Counter()
    ledger = hashlib.sha256()
    norms, losses = [], []
    for i,line in enumerate(log.read_text().splitlines(),1):
        v = json.loads(line)
        ids = v["indices"]
        if i==1:
            check(pre["first"]==v,"load and first train batch differ")
        check(i==v["step"] and len(ids)==len(set(ids))==16 and v["lr"]>0 and v["norm"]>0
              and np.isfinite([v["loss"],v["lr"],v["norm"],*v["terms"].values()]).all(),
              "invalid train step")
        check(all(rows[k]["part"]=="fit" and rows[k]["frames"]==(90,180)[i%2] for k in ids)
              and Counter(rows[k]["kind"] for k in ids)=={k:m for k,(m,_) in SLOTS.items()},
              "wrong partition or batch")
        seen.update(ids)
        ledger.update(np.asarray(ids,dtype="<i4").tobytes())
        norms.append(v["norm"])
        losses.append(v["loss"])
    check(ledger.hexdigest()==meta["sampling_sha256"] and len(norms)==STEPS
          and set(seen)=={i for i,v in enumerate(rows) if v["part"]=="fit"},"missing fit sample")
    return dict(seed=seed, sampled=sum(seen.values()), distinct=len(seen), log=sha256(log),
                clip_count=sum(x>1 for x in norms), peak=max(norms),
                median_first100=float(np.median(losses[:100])), median_last100=float(np.median(losses[-100:])),
                visits=[min(seen.values()),max(seen.values())])


def audit():
    rows=load_json(output()/"rollout/rows.json")
    summary={}
    for key in ("fit","dev"):
        part=[v for v in rows if v["part"]==key]
        summary[key]={k:len({v[k] for v in part}) for k in ("actor","group","prefix","prefix_id")}
        summary[key]["proposals"]=len(part)
    for k in ("actor","group","prefix"):
        check(not {v[k] for v in rows if v["part"]=="fit"} & {v[k] for v in rows if v["part"]=="dev"},
              "overlapping sets")
    summary["runs"]=[inspect(s,rows) for s in SEEDS]
    target=output()/"ledger.json"
    if target.exists():
        check(load_json(target)==summary,"evidence changed")
    else:
        write(target,summary)
    print(summary)


if __name__=="__main__":
    audit()
