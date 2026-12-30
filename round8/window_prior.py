"""Diagnostic only. Can the existing motion descriptor identify incomplete random crops?"""
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
from round1.codec import check,decode201,sha256
from round3.protocol import PACK,load_json,write
from .data import root,records
from .quality import descriptor


def weights(features,reference):
    """Within-source assignment without text labels, keypoints from another actor, or test cases."""
    d=np.square(np.asarray(features)-reference).sum(-1)
    check(d.ndim==1 and len(d)>0 and np.isfinite(d).all(),"nonfinite or absent crop")
    scale=max(float(np.median(d)),1.e-8)
    w=np.exp(-(d-d.min())/scale)
    return w/w.sum()


def main():
    from .crop_audit import observe
    mean=np.load(Path(os.environ["HYROOT"])/"stats/Mean.npy",allow_pickle=False).reshape(-1)[75:135]
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    data=records()[0]
    control=load_json(root()/"crop_audit.json")
    seen=defaultdict(list)
    observed=defaultdict(list)
    for _,x,mask,_,source,key in data:
        if source!="real" or key is None or len(x)<75:
            continue
        ref=descriptor(x,mask,rest)
        for n in (75,90):
            count=len(x)-n+1
            if count<1:
                continue
            features=[descriptor(x[i:i+n],mask,rest) for i in range(count)]
            w=weights(features,ref)
            ess=float(1./(count*(w@w)))
            seen[key,n].append(ess)
            if "real_"+key not in control["arms"]:
                continue
            # Score only after all weights for this observation have been determined.
            z=np.zeros((len(x),201),np.float32)
            z[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
            z[:,75:135]=np.where(mask.repeat(6),x,mean)
            c=decode201(z,rest)
            j,q=[c[k].astype(float) for k in ("joints","pose_mats")]
            hit=np.array([observe(key,j[i:i+n],q[i:i+n])=="hit" for i in range(count)],float)
            observed[key,n].append([hit.mean(),w@hit,ess])
    coverage={f"{k}_{n}":dict(n=len(arr),effective=float(np.mean(arr))) for (k,n),arr in sorted(seen.items())}
    out={}
    for (k,n),rows in sorted(observed.items()):
        plain,weighted,effective=np.mean(rows,axis=0).tolist()
        check(abs(plain-control["arms"]["real_"+k][str(n)]["mean"])<1.e-9,"bad uniform estimate")
        out[f"{k}_{n}"]=dict(n=len(rows),uniform=plain,weighted=weighted,effective=effective)
    check(len(out)==6 and len(coverage)==22,"data coverage")
    gate=all(r["weighted"]>r["uniform"] and r["effective"]>=.5 for r in out.values())
    print("WINDOW_CHECK",gate,out,flush=True)
    write(root()/"window_prior.json",dict(source=sha256(Path(__file__)),control=sha256(root()/"crop_audit.json"),
          quality=sha256(Path(__file__).with_name("quality.py")),coverage=coverage,summary=out,gate=gate))


if __name__=="__main__":
    main()
