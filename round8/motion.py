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
from .learn import weights as calibrated

STEPS=800
LR=8.e-5


def representation(physical,mask,valid,rest):
    y,allowed=features(physical,mask,rest)
    # Freeze the last observed value in padding before temporal filters.
    t=torch.arange(y.shape[1],device=y.device)
    last=valid.sum(1,keepdim=True)-1
    y=y.gather(1,t[None,:,None].minimum(last[:,:,None]).expand_as(y))
    # Relative wrist-to-shoulder coordinates complement torso-relative endpoints.
    rel=y[...,18:24]-y[...,6:12]
    y=torch.cat((y,rel),2)
    allowed=torch.cat((allowed,allowed[:,18:24]),-1)
    smooth=context_mean(y,4,1.45)
    def avg(a,offset=0):
        use=valid[:,offset:,None]
        return torch.where(use,a,0.).sum(1)/use.sum(1).clamp_min(1)
    def rms(a,eps,offset=0):
        return (avg(a.square(),offset)+eps**2).sqrt()
    mu=avg(smooth)
    z=smooth-mu[:,None]
    size=rms(z,.0035)
    # Per-axis spatial dispersion and movement reversals at multiple scales.
    # Log derivatives are relative, so narrow head axes are observable too.
    summary=[mu/.15,size.log(),rms(y-smooth,.0012).log()*.28]
    for lag in (4,10,19):
        diff=smooth[:,lag:]-smooth[:,:-lag]
        increments=rms(diff,.003,lag)
        summary.append(increments.log())
        if lag==10:
            change=diff[:,lag:]-diff[:,:-lag]
            summary.append(rms(change,.004,2*lag).log())
    # Direction independent path returning toward its initial range distinguishes
    # a raised hand from a moving hand. All supervised coordinates use this term.
    dv=torch.diff(smooth,dim=1)
    distance=torch.where(valid[:,1:,None],dv.abs(),0.).sum(1)
    travel=(distance-(smooth[:,-1]-smooth[:,0]).abs()).clamp_min(0.)
    summary.append(torch.log(.02+travel*90./(last+1)))
    summary.append(torch.asinh(z.amax(1)/.026))
    summary.append(torch.asinh(z.amin(1)/.026))
    return torch.stack(summary,1),allowed


def aligned(pred,real,mask,valid,rest):
    a,use=representation(pred,mask,valid,rest)
    b,_=representation(real,mask,valid,rest)
    def sort(x):
        return x.unflatten(0,(-1,4)).sort(1).values.flatten(0,1)
    # Trim low-confidence tails toward the group centre, without filtering donors.
    v=sort(b)
    center=v.unflatten(0,(-1,4)).mean(1).repeat_interleave(4,0)
    expected=.7*v+.3*center
    delta=sort(a)-expected
    robust=(delta.square()+.075**2).sqrt()-.075
    return ((robust*use[:,None]).sum(-1)/use.sum(-1,keepdim=True).clamp_min(1)).mean()


def rollout(model,batch,data):
    _,noise,clean,_,text,words,mask,valid,_=batch
    n=data.n
    m,ok=mask[:n],valid[:n]
    ctx=model.encode(text[:n],words[:n])[0]
    x=noise[:n]
    for i in range(16):
        t=torch.full((n,),i/16.,device=x.device)
        with torch.set_grad_enabled(i>=11):
            x=x+model(x,t,ctx,m,ok)/16.
    return aligned(x*data.std+data.mu,clean[:n]*data.std+data.mu,m,ok,data.rest)


def weights(seed,device="cuda"):
    _,src=calibrated(seed,"cpu")
    d=root()/"motion"/str(seed)
    meta=load_json(d/"verified.json")
    f=d/"flow.npz"
    check(meta["verified"] and meta["start"]==src["sha256"] and meta["steps"]==STEPS
          and meta["seed"]==seed and meta["code"]==sha256(Path(__file__))
          and meta["sha256"]==sha256(f) and meta["log"]==sha256(d/"updates.jsonl"),"unverified motion model")
    return restore(f,device),meta


def train(seed,run):
    init()
    net,parent=calibrated(seed)
    net.train()
    data=Corpus(net,seed+2317)
    check(data.summary==parent["corpus"],"sampling protocol")
    path=root()/"motion"
    path.mkdir(exist_ok=True)
    d=path/str(seed)
    check(not d.exists(),"stage exists")
    spec=dict(seed=seed,lr=LR,start=parent["sha256"],steps=STEPS,batch=data.b,corpus=data.summary,
              code=sha256(Path(__file__)),scale=.68)
    guard=path/f"load_{seed}.json"
    if run:
        check(spec==load_json(guard),"missing load check")
        d.mkdir()
        write(d/"settings.json",spec)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed+2318)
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
                print("MOTION",seed,i,v,round(time.monotonic()-start,2),flush=True)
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
            assess(*weights(seed,"cpu"),"motion")
    else:
        check(a.seed in SEEDS,"missing seed")
        train(a.seed,a.run)
