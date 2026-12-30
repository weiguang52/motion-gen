"""Dual-seed, local-only fine-tuning from the two released R8 episodes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from round1.codec import check,sha256
from round3.protocol import load_json,write
from round4.baselines import init
from round6.train import snapshot
from round7.learn import loss,restore,SEEDS
from round8.data import parent as source7,TEXT
from round8.episode import weights as previous,library,signature
from round8.field import Evidence
from .cycles import dynamics,target,distance
from .data import root
from .windows import Corpus,DURATIONS

SAVES=(400,800)
STEPS=max(SAVES)
LR=8.e-5


def recipe():
    return {n:sha256(Path(__file__).with_name(n+".py")) for n in ("data","windows","cycles","train")}


@torch.no_grad()
def collect(data):
    data.anchor=library(data)
    dev=data.data.device
    data.evidence=Evidence().to(dev).eval()
    captions=load_json(source7()/"teacher/manifest.json")["captions"]+TEXT
    lex=np.stack([data.evidence.lexicon(t) for t in captions])
    data.cover=torch.as_tensor(lex,device=dev)
    # Equally weighted independent donors; two within-donor quantiles of
    # the temporal distribution per duration. Never select a test window.
    out=[]
    for level in (0,1,3,5):
        length=DURATIONS[level]
        groups=[]
        for k in data.keys:
            ids=data.bins["real",k]
            offset=[np.searchsorted(data.probs[i][level].cumsum(),q)
                    for i in ids for q in (.28,.72)]
            ix=torch.as_tensor(ids,device=dev).repeat_interleave(2)
            t=torch.arange(length,device=dev)[None]
            pos=t+torch.as_tensor(offset,device=dev)[:,None]
            ok=pos<data.length[ix,None]
            x=data.data[ix[:,None],pos.clamp_max(299)]*data.std+data.mu
            y,u=dynamics(x,data.mask[ix],ok,data.rest)
            groups.append(target(y,u))
        out.append([torch.stack(z) for z in zip(*groups)])
    data.ref,data.scale,data.weight=[torch.stack(z) for z in zip(*out)]


def rollout(net,batch,data):
    # Follow the R8 single-draw prior and use the same calibrated evidence
    # as serving. Only this training surrogate omits the native Lite blend.
    n=data.n
    dev=data.data.device
    m=batch[6][:n]
    group=torch.arange(n//4,device=dev)
    tier=torch.as_tensor(data.rand.choice(4,len(group),p=[.46,.23,.10,.21]),device=dev)
    duration=torch.as_tensor([75,90,120,180],device=dev)[tier].repeat_interleave(4)
    ok=torch.arange(180,device=dev)[None]<duration[:,None]
    ii=data.phrases[:n]
    ctx,parts,trust=data.evidence(net,data.text[ii],data.lexical[ii],data.cover[ii])
    a=.65*((180-duration)/90.).clamp(0.,1.)
    conf=(parts*trust).repeat_interleave(6,-1)
    x=batch[1][:n]
    mean=(x*ok[...,None]).sum(1)/duration[:,None]
    x=x-mean[:,None]*(a[:,None,None]*conf[:,None])
    for i in range(16):
        with torch.set_grad_enabled(i>=9):
            t=torch.full((n,),i/16.,device=dev)
            x=x+net(x,t,ctx,parts,ok)/16.
    clean=x*data.std+data.mu
    def ordered(y):
        return y.unflatten(0,(-1,4)).sort(1).values.flatten(0,1)
    y,use=signature(clean,m,ok,data.rest)
    d=ordered(y)-data.anchor
    robust=(d.square()+.09**2).sqrt()-.09
    old=((robust*use[:,None]).sum(-1)/use.sum(-1,keepdim=True).clamp_min(1)).mean()
    obs,_=dynamics(clean,m,ok,data.rest)
    ref=data.ref[tier,group].flatten(0,1)
    scale,w=[v[tier,group].repeat_interleave(4,0) for v in (data.scale,data.weight)]
    return old,distance(ordered(obs),ref,scale,w)


def weights(seed,device="cuda",stage="s800"):
    check(seed in SEEDS and stage in {f"s{k}" for k in SAVES},"unrecognized checkpoint")
    _,parent=previous(seed,"cpu")
    d=root()/"train"/str(seed)
    r=load_json(d/"verified.json")
    f=d/(stage+".npz")
    check(r["code"]==recipe() and r["start"]==parent["sha256"] and
          r["seed"]==seed and r["steps"]==STEPS and r["log"]==sha256(d/"updates.jsonl")
          and sha256(f)==r["files"][stage] and r["replayed"]
          and r["corpus"]["plan"]==sha256(root()/"windows.json"),"checkpoint identity")
    return restore(f,device),dict(r,sha256=r["files"][stage],selection=stage)


def train(seed,run):
    init()
    net,parent=previous(seed)
    data=Corpus(net,seed+9020)
    check(data.original==parent["corpus"],"R8 bank mismatch")
    check(len(data.rows)==1093 and data.b==52,"wrong draw plan")
    collect(data)
    check(all(v.isfinite().all() for v in (data.ref,data.anchor,data.weight,data.scale)),"bad reference")
    net.train()
    folder=root()/"train"
    folder.mkdir(exist_ok=True)
    d=folder/str(seed)
    guard=folder/f"load_{seed}.json"
    spec=dict(code=recipe(),seed=seed,lr=LR,start=parent["sha256"],steps=STEPS,
              batch=data.b,corpus=data.summary,episode=.62,cycle=.85,saves=list(SAVES))
    check(not d.exists(),"existing checkpoint directory")
    if run:
        check(load_json(guard)==spec,"unmatched preflight")
        d.mkdir()
        write(d/"settings.json",spec)
    gen=torch.Generator(device="cuda").manual_seed(seed+9021)
    optim=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    before={k:p.detach().clone() for k,p in net.named_parameters()}
    seen,counts,durations=Counter(),Counter(),Counter()
    start=time.monotonic()
    files={}
    log=open(d/"updates.jsonl","x") if run else None
    try:
        for i in range(1,(STEPS if run else 3)+1):
            batch,pick=data.batch(gen)
            ids=torch.as_tensor(pick,device=data.data.device)
            data.phrases=data.lookup[ids,torch.randint(0,2,ids.shape,device=ids.device,generator=gen)]
            seen.update(pick)
            counts.update("short" if j>=data.previous else data.origins[j] for j in pick)
            durations.update(DURATIONS[k] for k in data.last[0])
            optim.zero_grad(set_to_none=True)
            prior=loss(batch,net,data)[0]
            whole,cycles=rollout(net,batch,data)
            total=prior+spec["episode"]*whole+spec["cycle"]*cycles
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            eta=LR*min(i/40.,1.)*(.2+.4*(1.+math.cos(i*math.pi/STEPS)))
            optim.param_groups[0]["lr"]=eta
            optim.step()
            v=torch.stack((total,prior,whole,cycles,norm)).detach().cpu().tolist()
            check(np.isfinite(v).all() and min(v)>0.,"invalid update")
            if log:
                log.write(json.dumps(dict(step=i,loss=v[0],prior=v[1],whole=v[2],cycle=v[3],grad=v[4],
                              lr=eta,ids=pick,length_bins=data.last[0],offsets=data.last[1]),allow_nan=False)+"\n")
            if i%100==0 or i<=3:
                print("BOUT",seed,i,[round(j,5) for j in v],round(time.monotonic()-start,2),flush=True)
                if log:log.flush()
            if i in SAVES:
                stage=f"s{i}"
                f=d/(stage+".npz")
                files[stage]=snapshot(f,net)
                clone=restore(f,"cuda")
                check(all(torch.equal(x,clone.state_dict()[k]) for k,x in net.state_dict().items()) and
                      torch.equal(loss(batch,net.eval(),data)[0],loss(batch,clone,data)[0]),"replay drift")
                net.train()
    finally:
        if log:log.close()
    check(all(torch.isfinite(p).all() and not torch.equal(p,before[k])
              for k,p in net.named_parameters()),"no measurable update")
    if not run:
        write(guard,spec)
        print("LOAD_OK",seed,flush=True)
        return
    check(sum(counts.values())==STEPS*data.b and all(i in seen for i,f in enumerate(data.origins)
                    if f=="real"),"training coverage")
    write(d/"verified.json",dict(**spec,files=files,log=sha256(d/"updates.jsonl"),
          families=counts,durations=durations,observed=len(seen),replayed=True,
          short_draws=[seen[i] for i in range(data.previous,len(data.rows))],seconds=time.monotonic()-start))
    print("VERIFIED",seed,files,counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",choices=SEEDS,type=int,required=True)
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    train(a.seed,a.run)
