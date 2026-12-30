"""Train-only task-free local kinematic consistency. No detached trajectories at sampling."""
import argparse,math,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch

from round1.codec import check,sha256
from round3.protocol import write,load_json
from round4.baselines import init
from round6.contact import context_mean
from round6.train import snapshot
from round7.learn import loss,restore,SEEDS
from round7.kinetic import features
from .bank import Corpus
from .data import root
from .motion import weights as calibrated

STEPS=900
LR=9.e-5


def signature(physical,mask,valid,rest):
    """A common differentiable description of an entire local utterance.

    Observe complete movement bouts at several lags. The objective captures
    direction changes at any phase and does not impose a specific frequency.
    """
    xyz,available=features(physical,mask,rest)
    arm=xyz[...,18:24]-xyz[...,6:12]
    # Distances to a common anatomical landmark, using only the fixed rest
    # skeleton. Never take missing head, pelvis or leg data from a donor.
    reach=xyz[...,18:24].unflatten(-1,(2,3))
    to_head=torch.linalg.vector_norm(reach-(rest[15]-rest[9]),dim=-1)
    y=torch.cat((xyz[...,:6],arm,xyz[...,30:32],to_head),-1)
    use=torch.cat((available[:,:6],available[:,18:24],available[:,30:32],mask[:,1:3]),1)
    last=valid.sum(1,keepdim=True)-1
    ix=torch.arange(y.size(1),device=y.device)[None]
    edge=ix.minimum(last)[...,None].expand_as(y)
    z=context_mean(y.gather(1,edge),5,1.75).gather(1,edge)
    weight=(valid/valid.sum(1,keepdim=True).clamp_min(1))[...,None]
    mu=(z*weight).sum(1)
    delta=z-mu[:,None]
    dev=((delta.square()*weight).sum(1)+.003**2).sqrt()
    # Use a smooth maximum so that an isolated excursion is insufficient.
    def envelope(a):
        score=(a/.022).masked_fill(~valid[:,:a.size(1),None],-1.e4)
        return (a*score.softmax(1)).sum(1)
    summary=[mu/.13,dev.log(),envelope(z)/.10,-envelope(-z)/.10]
    for lag in (5,9,14,20):
        d=z[:,lag:]-z[:,:-lag]
        # A backtrack is the excess over direct distance. Two consecutive
        # reversals measure real movement even after the initial approach.
        rev=.5*(d[:,lag:].abs()+d[:,:-lag].abs()-(d[:,lag:]+d[:,:-lag]).abs())
        back=rev[:,lag:].minimum(rev[:,:-lag])
        summary.extend([(envelope(rev)+.013).log(),
                        1.55*(envelope(back)+.009).log(),
                        .6*((d.square()*weight[:,lag:]).sum(1)+.002**2).log()])
    return torch.stack(summary,1),use


def library(data):
    # Use all measured examples with equal weight in each group. No rank
    # cut on excursion, no extrema-based clips or temporally warped targets.
    ref=[]
    for k in data.keys:
        idx=data.bins["real",k]
        seq=data.data[idx]*data.std+data.mu
        valid=torch.arange(seq.size(1),device=seq.device)[None]<data.length[idx,None]
        desc,use=signature(seq,data.mask[idx],valid,data.rest)
        ranks=desc.sort(0).values.flatten(1)
        edges=torch.linspace(0.,4.,len(idx)+1,device=ranks.device)
        cdf=(edges[None]-torch.arange(4,device=ranks.device)[:,None]).clamp(0.,1.)
        window=(cdf.diff()@ranks).reshape(4,*desc.shape[1:])
        ref.append(.52*window+.48*desc.mean(0))
    return torch.cat(ref,0)


def rollout(model,batch,data):
    _,noise,_,_,text,words,mask,_,_=batch
    n=data.n
    m=mask[:n]
    # Short requests learn from whole real phrases. Sampling lengths are
    # shared by the four observations of a group, unrelated to its label.
    durations=data.rand.choice([75,90,120,180],size=n//4,p=[.39,.29,.12,.20])
    duration=torch.as_tensor(durations,device=m.device).repeat_interleave(4)
    ok=torch.arange(180,device=m.device)[None]<duration[:,None]
    ctx=model.encode(text[:n],words[:n])[0]
    x=noise[:n]
    for i in range(16):
        t=torch.full((n,),i/16.,device=x.device)
        with torch.set_grad_enabled(i>=10):
            x=x+model(x,t,ctx,m,ok)/16.
    y,use=signature(x*data.std+data.mu,m,ok,data.rest)
    pred=y.unflatten(0,(-1,4)).sort(1).values.flatten(0,1)
    d=pred-data.anchor
    robust=(d.square()+.09**2).sqrt()-.09
    return ((robust*use[:,None]).sum(-1)/use.sum(-1,keepdim=True).clamp_min(1)).mean()


def weights(seed,device="cuda"):
    _,src=calibrated(seed,"cpu")
    d=root()/"episode"/str(seed)
    meta=load_json(d/"verified.json")
    f=d/"flow.npz"
    check(meta["verified"] and meta["start"]==src["sha256"] and meta["steps"]==STEPS
          and meta["seed"]==seed and meta["code"]==sha256(Path(__file__))
          and meta["sha256"]==sha256(f) and meta["log"]==sha256(d/"updates.jsonl"),"unverified episode model")
    return restore(f,device),meta


def train(seed,run):
    init()
    net,parent=calibrated(seed)
    net.train()
    data=Corpus(net,seed+4239)
    check(data.summary==parent["corpus"],"sampling protocol")
    data.anchor=library(data)
    path=root()/"episode"
    path.mkdir(exist_ok=True)
    d=path/str(seed)
    check(not d.exists(),"stage exists")
    spec=dict(seed=seed,lr=LR,start=parent["sha256"],steps=STEPS,batch=data.b,corpus=data.summary,
              code=sha256(Path(__file__)),scale=.86)
    guard=path/f"load_{seed}.json"
    if run:
        check(spec==load_json(guard),"missing load check")
        d.mkdir()
        write(d/"settings.json",spec)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed+4240)
    seen,counts=Counter(),Counter()
    start=time.monotonic()
    before={k:p.detach().clone() for k,p in net.named_parameters()}
    log=open(d/"updates.jsonl","x") if run else None
    try:
        for i in range(1,(STEPS if run else 3)+1):
            batch,pick=data.batch(gen)
            seen.update(pick)
            counts.update(data.origins[j] for j in pick)
            opt.zero_grad(set_to_none=True)
            prior=loss(batch,net,data)[0]
            aux=rollout(net,batch,data)
            total=prior+spec["scale"]*aux
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            eta=LR*min(i/40.,1.)*(.2+.4*(1.+math.cos(i*math.pi/STEPS)))
            opt.param_groups[0]["lr"]=eta
            opt.step()
            v=torch.stack((total,prior,aux,norm)).detach().cpu().tolist()
            check(np.isfinite(v).all() and min(v)>0.,"invalid update")
            if log:
                log.write(json.dumps(dict(step=i,loss=v[0],prior=v[1],kinetic=v[2],grad=v[3],
                                          lr=eta,draws=pick),allow_nan=False)+"\n")
            if i%100==0:
                print("EPISODE",seed,i,v,round(time.monotonic()-start,2),flush=True)
                log.flush()
    finally:
        if log:log.close()
    check(all(torch.isfinite(p).all() and not torch.equal(p,before[k])
              for k,p in net.named_parameters()),"weight update")
    if not run:
        write(guard,spec)
        print("LOADED",seed,v,flush=True)
        return
    check(sum(counts.values())==STEPS*data.b and all(i in seen for i,f in enumerate(data.origins)
                    if f=="real"),"insufficient coverage")
    f=d/"flow.npz"
    h=snapshot(f,net)
    clone=restore(f,"cuda")
    check(all(torch.equal(v,clone.state_dict()[k]) for k,v in net.state_dict().items()) and
          torch.equal(loss(batch,net.eval(),data)[0],loss(batch,clone,data)[0]),"replay drift")
    write(d/"verified.json",dict(**spec,sha256=h,log=sha256(d/"updates.jsonl"),
          families=counts,observed=len(seen),verified=True,seconds=time.monotonic()-start))
    print("VERIFIED",seed,h,len(seen),counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",choices=SEEDS,type=int)
    p.add_argument("--probe",action="store_true")
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    if a.probe:
        from .probe import assess
        torch.set_num_threads(4)
        for seed in SEEDS:
            assess(*weights(seed,"cpu"),"episode")
    else:
        check(a.seed in SEEDS,"missing seed")
        train(a.seed,a.run)
