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
from .episode import weights as calibrated

STEPS=720
LR=8.e-5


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
    # Visibility is geometric. A wrist free to move above the hanging
    # position is observed separately from the approach to that position.
    h=xyz[...,18:24].unflatten(-1,(2,3))[...,1]
    elbows=xyz[...,12:18].unflatten(-1,(2,3))[...,1]
    shoulder=xyz[...,6:12].unflatten(-1,(2,3))[...,1]
    raised=torch.sigmoid((h-shoulder+.17)/.080)*torch.sigmoid((h-elbows+.025)/.065)
    both=raised.prod(-1,keepdim=True).expand(-1,-1,2)
    region=torch.cat((torch.ones_like(z[...,:6]),raised.repeat_interleave(3,-1),both,raised),-1)
    # A differentiable distribution over triangular stencils of either
    # polarity, conditioned on local pose. Avoid any phase or lag at inference.
    summary=[mu/.13,dev.log(),envelope(z)/.105,-envelope(-z)/.105]
    for lag in (6,9,13,17):
        dt=z[:,lag:]-z[:,:-lag]
        a,b,c=dt[:,:-2*lag],dt[:,lag:-lag],dt[:,2*lag:]
        w=region[:,lag:-2*lag]*region[:,2*lag:-lag]
        active=(w*region[:,:-3*lag]*region[:,3*lag:]+.0001)**.25
        use3=valid[:,3*lag:,None]
        def directed(a,b,c):
            # A soft minimum emphasizes the weakest leg of each movement.
            tri=torch.stack([a,-b,c],-1)
            value=-.011*torch.logsumexp(-tri/.011,-1)+.0121
            return torch.nn.functional.softplus(value*70.)/70.
        up,dn=directed(a,b,c),directed(-a,-b,-c)
        for v in (up,dn):
            z1=envelope(v*use3)
            z2=envelope(v*use3*active)
            summary.append(1.35*torch.asinh((.28*z1+.72*z2)/.022))
        # Longest excursions alone can be dominated by reaching or lowering.
        # Integrate the remaining change of direction across the observation.
        rev=.5*(dt[:,lag:].abs()+dt[:,:-lag].abs()-(dt[:,lag:]+dt[:,:-lag]).abs())
        count=(rev*valid[:,2*lag:,None]*region[:,lag:-lag]).sum(1)/lag
        summary.append(torch.asinh(count/.06))
        summary.append(.4*((dt.square()*weight[:,lag:]).sum(1)+.002**2).log())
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
        ref.append(.27*window+.73*desc.mean(0))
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
    # General reduction of the useful motion window near a continuation
    # boundary. Optimize the same rollout using only non-boundary dynamics.
    y,use=signature(x[:,9:]*data.std+data.mu,m,ok[:,9:],data.rest)
    pred=y.unflatten(0,(-1,4)).sort(1).values.flatten(0,1)
    d=pred-data.anchor
    robust=(d.square()+.09**2).sqrt()-.09
    return ((robust*use[:,None]).sum(-1)/use.sum(-1,keepdim=True).clamp_min(1)).mean()


def weights(seed,device="cuda"):
    _,src=calibrated(seed,"cpu")
    d=root()/"sustain"/str(seed)
    meta=load_json(d/"verified.json")
    f=d/"flow.npz"
    check(meta["verified"] and meta["start"]==src["sha256"] and meta["steps"]==STEPS
          and meta["seed"]==seed and meta["code"]==sha256(Path(__file__))
          and meta["sha256"]==sha256(f) and meta["log"]==sha256(d/"updates.jsonl"),"unverified sustain model")
    return restore(f,device),meta


def train(seed,run):
    init()
    net,parent=calibrated(seed)
    net.train()
    data=Corpus(net,seed+6142)
    check(data.summary==parent["corpus"],"sampling protocol")
    data.anchor=library(data)
    path=root()/"sustain"
    path.mkdir(exist_ok=True)
    d=path/str(seed)
    check(not d.exists(),"stage exists")
    spec=dict(seed=seed,lr=LR,start=parent["sha256"],steps=STEPS,batch=data.b,corpus=data.summary,
              code=sha256(Path(__file__)),scale=1.30)
    guard=path/f"load_{seed}.json"
    if run:
        check(spec==load_json(guard),"missing load check")
        d.mkdir()
        write(d/"settings.json",spec)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed+6143)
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
                print("SUSTAIN",seed,i,v,round(time.monotonic()-start,2),flush=True)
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
            assess(*weights(seed,"cpu"),"sustain")
    else:
        check(a.seed in SEEDS,"missing seed")
        train(a.seed,a.run)
