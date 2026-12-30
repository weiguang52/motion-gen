"""Retrospective audit of the supervised local data, not a sampler or a selection gate."""
from collections import Counter,defaultdict
import os
from pathlib import Path

import numpy as np
from round1.codec import check,decode201,sha256
from round3.protocol import PACK,write
from round4.hands import classify
from round7.protocol import cadence
from .data import records,root


def observe(k,j,q):
    if k=="clap":
        return "hit" if cadence(j,q)["closures"]>=2 else "fewer_than_two"
    return classify(j,q,k=="wave_r")["reason"]


def report():
    mean=np.load(Path(os.environ["HYROOT"])/"stats/Mean.npy",allow_pickle=False).reshape(-1)[75:135]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    rows=records()[0]
    windows=(75,90)
    per=defaultdict(list)
    for _,x,mask,_,source,key in rows:
        if key not in ("wave_r","wave_l","clap") or source not in ("real","paired"):
            continue
        z=np.zeros((len(x),201),np.float32)
        z[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        z[:,75:135]=np.where(mask.repeat(6),x,mean)
        c=decode201(z,rig)
        j,q=[c[k].astype(float) for k in ("joints","pose_mats")]
        full=observe(key,j,q)
        entry=dict(frames=len(j),full=full)
        for n in windows:
            if len(j)<n:
                continue
            # No stretching, padding, or cropping across source boundaries.
            entry[n]=Counter(observe(key,j[i:i+n],q[i:i+n]) for i in range(len(j)-n+1))
        per[source+"_"+key].append(entry)
    summary={}
    for k,arr in sorted(per.items()):
        d=dict(n=len(arr),full=Counter(row["full"] for row in arr),
               max_frames=max(row["frames"] for row in arr))
        for n in windows:
            candidates=[a[n] for a in arr if n in a]
            chance=np.array([c["hit"]/sum(c.values()) for c in candidates])
            check(len(chance)>0,"no full window")
            d[str(n)]=dict(eligible=len(candidates),full=sum(a["full"]=="hit" for a in arr if n in a),
                    mean=float(chance.mean()),none=int((chance==0.).sum()),all=int((chance==1.).sum()),
                    windows=sum(candidates,Counter()))
        print(k,d,flush=True)
        summary[k]=d
    write(root()/"crop_audit.json",dict(arms=summary,source=sha256(Path(__file__)),scores=sha256(root()/"agreement.json")))


if __name__=="__main__":
    report()
