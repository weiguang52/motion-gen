"""Post-hoc diagnostic on training windows. Not imported by training or inference."""
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
from round1.codec import decode201,check,sha256
from round3.protocol import write,load_json,PACK
from round8.crop_audit import observe
from round8.data import records
from .data import root,load_delta
from .windows import DURATIONS


def audit():
    path=root()/"windows.json"
    prob=load_json(path)["rows"]
    mean=np.load(Path(os.environ["HYROOT"])/"stats/Mean.npy",allow_pickle=False).reshape(-1)[75:135]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    table=defaultdict(list)
    for sid,x,m,_,src,k in records()[0]+load_delta():
        if src!="real" or k not in ("wave_r","wave_l","clap"):
            continue
        family="new" if sid.startswith("short_") else "old"
        z=np.zeros((len(x),201),np.float32)
        z[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        z[:,75:135]=np.where(m.repeat(6),x,mean)
        c=decode201(z,rig)
        j,q=[c[t].astype(float) for t in ("joints","pose_mats")]
        for n in (75,90):
            if len(x)<n:
                continue
            val=np.array([float(observe(k,j[i:i+n],q[i:i+n])=="hit") for i in range(len(x)-n+1)])
            p=prob[sid][DURATIONS.index(n)]["p"]
            check(len(p)==len(val) and np.isclose(sum(p),1.),"window size")
            table[f"{family}_{k}_{n}"].append([val.mean(),val@p])
    out={}
    for key,values in sorted(table.items()):
        a,b=np.mean(values,axis=0)
        print(key,len(values),round(a,4),round(b,4),flush=True)
        out[key]=dict(eligible=len(values),uniform=float(a),weighted=float(b))
    write(root()/"crop_audit.json",dict(source=sha256(path),results=out))


if __name__=="__main__":
    audit()
