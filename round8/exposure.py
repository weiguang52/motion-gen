"""Retrospective transfer audit, deliberately kept outside both training and inference."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from round1.codec import check,sha256
from round3.protocol import PACK,load_json,write
from round5.diagnose import inspect
from round7.learn import SEEDS
from .bank import distribution
from .data import root,records
from .field import weights
from .quality import load

STAGES=("calibrated","motion","episode")


def history(seed,rows):
    net,meta=weights(seed,"cpu")
    check(meta["sha256"]==sha256(root()/STAGES[-1]/str(seed)/"flow.npz"),"candidate mismatch")
    counts=Counter()
    sources=Counter()
    times=0.
    total=0
    for stage in STAGES:
        d=root()/stage/str(seed)
        cfg=load_json(d/"verified.json")
        check(cfg["log"]==sha256(d/"updates.jsonl"),"training audit checksum")
        log=[json.loads(r) for r in (d/"updates.jsonl").read_text().splitlines()]
        check(len(log)==cfg["steps"] and all(x["step"]==i and len(x["draws"])==52 and
              np.isfinite([x["grad"],x["loss"]]).all() and x["grad"]>0 for i,x in enumerate(log,1)),
              "incomplete training record")
        counts.update(idx for r in log for idx in r["draws"])
        times+=cfg["seconds"]
        total+=cfg["steps"]
    for i,n in counts.items():
        sources[rows[i][4]]+=n
    actual={rows[j][0] for j in counts if rows[j][4]=="real"}
    check(len(actual)==507 and total==2420 and sum(sources.values())==total*52,"wrong population")
    info=dict(seen=len(counts),sources=sources,updates=total,seconds=times,real=len(actual),
              weights=meta["sha256"],parameters=sum(v.numel() for v in net.parameters()))
    return counts,info


def audit():
    rows,phrases,_,_=records()
    quality=load()
    logs=[history(s,rows) for s in SEEDS]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    stats=Path(os.environ["HYROOT"])/"stats"
    mean=np.load(stats/"Mean.npy",allow_pickle=False).reshape(-1)[75:135]
    labels=sorted({k for *_,o,k in rows if o=="paired"})
    report={}
    for k in labels:
        use=[i for i,r in enumerate(rows) if r[-2:]==("paired",k)]
        good=[]
        for i in use:
            _,local,mask,*_=rows[i]
            z=np.zeros((len(local),201),np.float32)
            z[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
            z[:,75:135]=np.where(mask.repeat(6),local,mean)
            evidence=inspect(z,0,rig,k)
            good.append(int(evidence.get("exact",evidence["raw"])))
        score=np.array([quality[rows[j][0]]["quality"] for j in use])
        p,w=distribution(score)
        measured=[]
        for counts,rec in logs:
            draws=np.array([counts[i] for i in use])
            measured.append(dict(teacher=int(draws.sum()),proxy=int(draws@good),slot=rec["updates"]))
        record=dict(n=len(use),aligned=sum(good),credit=p,weighted=float(w@good),observed=measured)
        report[k]=record
        print(k,sum(good),round(p,3),round(w@good,3),[(m["teacher"],m["proxy"]) for m in measured])
    out=dict(train=[info for _,info in logs],paired=report,code=sha256(Path(__file__)),
             prompts=len(phrases),scores=sha256(root()/"agreement.json"))
    print("VERIFIED",out["train"])
    write(root()/"exposure.json",out)


if __name__=="__main__":
    audit()
