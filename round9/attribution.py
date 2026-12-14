"""Post-lock, offline attribution only. One draw, two reads of the same fixed terminal state.

The service never imports this module. Nothing is selected, returned to a requester,
cached as a candidate, or used to fit a model or change the frozen acceptance scores.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from round1.codec import check,decode201,sha256
from round3.protocol import load_json,write
from round3.metrics import geodesic
from round4.baselines import init,datasets
from round5.clean import digest
from round5.rig import rebase
from round7.learn import SEEDS
from round7.metrics import evaluate
from round8.center import Single
from .binding import install
from .bridge import roster
from .data import root
from .witness import template,check_mesh


def subset():
    data=roster()
    rows=[]
    for tag in ("primary","swap","novel","crossed","stability"):
        for r in data[tag]:
            if tag in ("primary","swap") and r["condition"]!="express":continue
            if tag=="stability" and r["turn"]!=1:continue
            rows.append(dict(r,category=tag))
    check(len(rows)==200*2+192+256+128,"probe population")
    return rows


def paired(engine,original,batch,past,n):
    """Preserve the one generated draw. Replay only its last geometric transform offline."""
    calls=[]
    end=engine.ad.terminal

    def record(*args):
        calls.append(args)
        return end(*args)

    with patch.object(engine.ad,"terminal",record):
        on=engine.draw(batch,past,20,n)
    check(len(calls)==1,"expected one terminal state")
    args=calls[0]
    with patch.object(engine.ad,"fingers",original):
        residual=end(*args)
    x=args[0]
    off=(x+residual/16.)[:,:n]*engine.std+engine.mu
    check(on.shape==(len(batch),20+n,201) and torch.equal(off[:,:,:99],on[:,20:,:99]),
          "a non-arm channel changed")
    return torch.cat([on[:,:20],off],dim=1).cpu().numpy(),on.cpu().numpy()


def inspect(x,r,rig,display):
    mode={"crossed":"primary","stability":"turns"}.get(r["category"],r["category"])
    raw=evaluate(x,r,rig,mode)
    y,j=rebase(x,rig,display)
    visible=evaluate(y,r,display,mode)
    v=dict(passed=int(raw["continuous_success"]),display=int(visible["continuous_success"]),
           seam=int(raw["seam_ok"]),peak=raw["angular_peak"])
    kind=r["action"]
    if kind in ("clap","salute"):
        mesh=check_mesh(dict(native=y[20:],rest=display),kind)
        v.update(intersection=int(bool(mesh["cross"])),events=len(mesh["frames"]))
    a=decode201(x[20:],rig)["pose_mats"]
    return v,j[20:,20:22],a[:,16:22]


def compare(a,b,r,rig,display):
    va,ja,qa=inspect(a,r,rig,display)
    vb,jb,qb=inspect(b,r,rig,display)
    da=geodesic(qa,qb)
    # Exact matches can have round-off in the orthogonality of the decoded matrices.
    da[np.all(qa==qb,axis=(-2,-1))]=0.
    return dict(before=va,after=vb,wrist_cm=100.*float(np.linalg.norm(ja-jb,axis=-1).max()),
               shoulder=float(da[:,:2].max()),elbow=float(da[:,2:4].max()),wrist=float(da[:,4:].max()),
               any_joint=float(da.max()),identical=bool(np.array_equal(a,b)),action=r["action"],
               frames=r["future_frames"],case=r["case_id"],tag=r["category"])


def summary(items):
    d={}
    for side in ("before","after"):
        d[side]={key:sum(v[side].get(key,0) for v in items)
                 for key in ("passed","display","seam","intersection","events")}
    for quantity in ("wrist_cm","shoulder","elbow","wrist","any_joint"):
        d[quantity]=np.percentile([v[quantity] for v in items],[50,95,100]).tolist()
    d.update(n=len(items),unchanged=sum(v["identical"] for v in items))
    for key in ("passed","display"):
        d[key+"_gains"]=sum(v["after"][key]>v["before"][key] for v in items)
        d[key+"_losses"]=sum(v["after"][key]<v["before"][key] for v in items)
    return d


@torch.no_grad()
def run(seed):
    init()
    rows=subset()
    _,past=datasets()
    display=template()[0][0]
    engine=Single(rows,seed,"episode")
    out=root()/"terminal"
    out.mkdir(exist_ok=True)
    path=out/f"{seed}.json"
    check(not path.exists(),"already audited")
    try:
        original=engine.ad.fingers
        adapter=install(engine.ad,seed)
        locked=load_json(root()/"http"/f"r9_{seed}"/"identity.json")
        check(locked["adapter"]==adapter,"incorrect adapter")
        cases=[]
        grouped=defaultdict(list)
        for n in (75,90,180):
            chosen=[r for r in rows if r["future_frames"]==n]
            for i in range(0,len(chosen),10):
                batch=chosen[i:i+10]
                old,new=paired(engine,original,batch,past,n)
                for r,x,y in zip(batch,old,new):
                    history=past[r["prefix_id"]]
                    check(np.array_equal(history["hy"],x[:20]),"changed prefix")
                    u=compare(x,y,r,history["rest_joints"],display)
                    cases.append(u)
                    grouped[r["category"]].append(u)
                    grouped[r["category"]+"_"+r["action"]].append(u)
            print("ENDPOINT",seed,n,len(chosen),flush=True)
        check(len(cases)==len(rows) and len({(v["tag"],v["case"]) for v in cases})==len(rows),
              "probe count")
        stats={k:summary(s) for k,s in grouped.items()}
        write(path,dict(code=sha256(Path(__file__)),model=adapter,rows=digest(rows),
              lock=sha256(root()/"selection.json"),cases=cases,stats=stats))
        print("TERMINAL_EFFECT",seed,[(k,v["before"]["display"],v["after"]["display"],
              round(v["any_joint"][2],1)) for k,v in stats.items() if "_" not in k],flush=True)
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    run(p.parse_args().seed)
