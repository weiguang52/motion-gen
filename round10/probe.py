"""Optional read-only sampling probe. No choice of seed, model or accepted result is made here."""
from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np
import torch

from round1.codec import check,sha256
from round3.metrics import geodesic
from round3.protocol import write
from round4.baselines import datasets,init
from round4.geometry import matrices
from round7.learn import SEEDS
from round8.center import Single
from round9.binding import install as r9
from .binding import install as r10
from .onset import records
from .bridge import roster
from .data import root


def describe(local):
    """Measure before/after projection on the same two joints without altering tensors."""
    b,t,_=local.shape
    y=local.reshape(b,t,2,6)
    q=matrices(y).cpu().numpy().astype(float)
    speed=geodesic(q[:,1:],q[:,:-1])*30.
    columns=y.cpu().numpy().astype(float).reshape(b,t,2,3,2)
    singular=np.linalg.svd(columns,compute_uv=False)[...,-1]
    check(np.isfinite(speed).all() and np.isfinite(singular).all(),"nonfinite diagnostic")
    out=[]
    for v,c in zip(speed,singular,strict=True):
        i,j=np.unravel_index(np.argmax(v),v.shape)
        out.append(dict(peak=round(float(v[i,j]),3),frame=int(i+1),joint=int(j+16),
                        early_min=round(float(c[:15].min()),6),
                        min_pair=round(float(c[i:i+2,j].min()),6),
                        late_max=round(float(v[14:].max()),3)))
    return out


def draw(engine, rows, past, length):
    # Read the terminal input in a private eager sampler. The original call and
    # return value stay unchanged. Never modify the CUDA graph or serving code.
    original=engine.ad.terminal
    snapshot=[]
    def watch(x,v,aux,mu,std,keep):
        check(not snapshot,"more than one terminal call")
        y=(x[:,:length,99:111]+v[:,:length,99:111]/16.)*torch.where(
            keep[99:111],std[99:111],0.)+mu[99:111]
        snapshot.append(y.detach().clone())
        return original(x,v,aux,mu,std,keep)
    engine.ad.terminal=watch
    try:
        out=engine.draw(rows,past,20,length)
    finally:
        del engine.ad.terminal
    check(len(snapshot)==1 and out.shape==(len(rows),length+20,201),"bad terminal probe")
    return describe(snapshot[0]),describe(out[:,20:,99:111])


@torch.no_grad()
def run(seed):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="1" and torch.cuda.device_count()==1,
          "research device only")
    init()
    tasks=roster()["crossed"]
    check(len(tasks)==256 and len({r["case_id"] for r in tasks})==256,"probe task mismatch")
    _,past=datasets()
    captured=records()
    target=root()/"probe"
    target.mkdir(exist_ok=True)
    path=target/f"{seed}.json"
    check(not path.exists(),"do not overwrite a diagnostic run")
    engine=Single(tasks,seed,"episode")
    output={}
    try:
        for v,bind in ((9,r9),(10,r10)):
            role=f"r{v}_{seed}"
            model=bind(engine.ad,seed)
            cases={}
            for n in (90,180):
                batch=[r for r in tasks if r["future_frames"]==n]
                for i in range(0,len(batch),8):
                    rows=batch[i:i+8]
                    before,after=draw(engine,rows,past,n)
                    for row,a,b in zip(rows,before,after,strict=True):
                        k=row["case_id"]
                        display=captured[role]["items"][k]
                        cases[k]=dict(before=a,after=b,display=display)
                print("PROBE",role,n,len(cases),flush=True)
            check(len(cases)==256,"probe incomplete")
            output[role]=dict(model=model,cases=cases)
            print("OBSERVED",role,analyze(cases),flush=True)
    finally:
        engine.ad.remove()
    write(path,dict(seed=seed,code=sha256(Path(__file__)),onset=sha256(root()/"onset.json"),roles=output))


def analyze(cases):
    def value(items):
        if not items:return {}
        def count(fn):return sum(int(fn(r)) for r in items)
        def med(fn):return round(float(np.median([fn(r) for r in items])),4)
        return dict(n=len(items),
                    before=count(lambda r:r["before"]["peak"]>1000),
                    after=count(lambda r:r["after"]["peak"]>1000),
                    same_step=count(lambda r:r["before"]["frame"]==r["display"]["frame"]
                                     and r["before"]["joint"]==r["display"]["joint"]),
                    min_axis=med(lambda r:r["before"]["early_min"]),
                    delta=med(lambda r:abs(r["after"]["peak"]-r["before"]["peak"])),
                    peak=[med(lambda r:r[key]["peak"]) for key in ("before","after","display")])
    return {k:value([r for r in cases.values() if r["display"]["high"]==b])
            for k,b in (("bursts",True),("other",False))}


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    run(p.parse_args().seed)
