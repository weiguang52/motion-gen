"""Training-only ablation. Match the natural distribution of local movement, not a clock."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import time

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import PACK, load_json, write
from round4.geometry import matrices
from round4.baselines import init
from round6.train import snapshot
from .data import root
from .bank import Corpus
from .learn import restore, weights, loss, SEEDS

EXTRA=720
LR=6.e-5


def features(x, use, rest):
    """Only local rotations. No donor pelvis, compensating trunk or leg channels."""
    q=matrices(x.unflatten(-1,(10,6)))
    head=q[:,:,0]@q[:,:,3]
    fwd=head[...,2]*.19
    up=head[...,1]*.19
    shoulder=q[:,:,1:3]
    def transform(q,v):
        return (q@v.unsqueeze(-1)).squeeze(-1)
    start=rest[13:15]-rest[9]
    upper=shoulder@q[:,:,4:6]
    lower=upper@q[:,:,6:8]
    wrist_rot=lower@q[:,:,8:10]
    arm=start+transform(shoulder,rest[16:18]-rest[13:15])
    elbow=arm+transform(upper,rest[18:20]-rest[16:18])
    wrist=elbow+transform(lower,rest[20:22]-rest[18:20])
    # Per-axis directions and interlimb separations. The same features are
    # used for every labelled training example, independent of its motion verb.
    vectors=torch.cat([fwd[:,:,None],up[:,:,None],arm,elbow,wrist,wrist_rot[...,1]*.12],2)
    active=torch.cat([use[:,:1].expand(-1,2),use[:,1:3].repeat(1,4)],-1)
    separations=torch.stack([torch.linalg.vector_norm(j[:,:,0]-j[:,:,1],dim=-1)
                             for j in (elbow,wrist)],-1)
    both=use[:,1:3].prod(1,keepdim=True).expand(-1,2)
    return torch.cat((vectors.flatten(-2),separations),-1),torch.cat((active.repeat_interleave(3,1),both),1)


def moments(y,valid):
    # Padded tails must not affect either the signal or its increments.
    valid=valid[...,None]
    def mean(x,m):
        return torch.where(m,x,0.).sum(1)/m.sum(1).clamp_min(1)
    mu=mean(y,valid)
    sd=(mean((y-mu[:,None]).square(),valid)+.004**2).sqrt()
    summary=[mu/.12,sd.log()]
    for lag in (1,3,6,12,24):
        d=y[:,lag:]-y[:,:-lag]
        ok=valid[:,lag:] & valid[:,:-lag]
        rms=(mean(d.square(),ok)+.0015**2).sqrt()
        summary.append(rms.log())
    return torch.stack(summary,1)


def discrepancy(y,target,valid,mask,rest):
    a,m=features(y,mask,rest)
    b,_=features(target,mask,rest)
    def sort(x):
        return moments(x,valid).unflatten(0,(-1,4)).sort(dim=1).values.flatten(0,1)
    # Match four-sample empirical marginals. No ranking or deleting donors by
    # amplitude. The examples of a given label need not have the same phase.
    z=sort(a)-sort(b)
    robust=(z.square()+.08**2).sqrt()-.08
    return ((robust*m[:,None]).sum(-1)/m.sum(-1,keepdim=True).clamp_min(1)).mean()


def rollout(batch,net,data,rest):
    _,noise,clean,_,text,words,mask,valid,_=batch
    # Each consecutive group of four is one class: three measured donors and
    # one unconditioned-on-history Lite replay. Other clips retain the flow loss.
    active=slice(0,40)
    m=mask[active]
    ok=valid[active]
    ctx=net.encode(text[active],words[active])[0]
    x=noise[active]
    for i in range(16):
        t=torch.full((len(x),),i/16.,device=x.device)
        # Truncated backpropagation only affects the auxiliary training objective.
        if i<12:
            with torch.no_grad():
                x=x+net(x,t,ctx,m,ok)/16.
        else:
            x=x+net(x,t,ctx,m,ok)/16.
    return discrepancy(x*data.std+data.mu,clean[active]*data.std+data.mu,ok,m,rest)


def code():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in ("kinetic","probe")}


def verified(seed,device="cuda"):
    _,parent=weights(seed,"cpu")
    folder=root()/"kinetic_train"/str(seed)
    d=load_json(folder/"verified.json")
    f=folder/"local.npz"
    check(d["seed"]==seed and d["original"]==parent["sha256"] and
          d["extra"]==EXTRA and d["source"]==code() and d["exact"] and
          sha256(folder/"log.jsonl")==d["log"] and sha256(f)==d["sha256"],"kinetic ablation integrity")
    return restore(f,device),dict(**d,corpus=parent["corpus"])

def train(seed,run):
    init()
    model,parent=weights(seed)
    rng=np.random.default_rng(seed+711)
    gen=torch.Generator(device="cuda").manual_seed(seed+717)
    rest=torch.as_tensor(np.load(PACK/"rest.npy",allow_pickle=False),dtype=torch.float32,device="cuda")
    data=Corpus(model)
    check(data.summary==parent["corpus"],"training set changed")
    model.train()
    base=root()/"kinetic_train"
    folder=base/str(seed)
    ref=base/f"initial_{seed}.json"
    check(load_json(ref)["source"]==code()["probe"] and not folder.exists(),"unpaired control")
    conf=dict(original=parent["sha256"],seed=seed,extra=EXTRA,lr=LR,source=code(),batch=48,
              reference=sha256(ref),before=parent["steps"])
    dry=base/f"preflight_{seed}.json"
    model_before={k:v.detach().clone() for k,v in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True)
    if run:
        check(load_json(dry)==conf,"missing load check")
        folder.mkdir()
        write(folder/"settings.json",conf)
    log=open(folder/"log.jsonl","x") if run else None
    seen=Counter()
    start=time.monotonic()
    try:
        for i in range(1,1+(EXTRA if run else 3)):
            batch,idx=data.batch(rng,gen)
            seen.update(idx)
            opt.zero_grad(set_to_none=True)
            base_loss,_=loss(batch,model,data)
            dyn=rollout(batch,model,data,rest)
            total=base_loss+.18*dyn
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
            eta=LR*min(1.,i/40.)*(.2+.8*.5*(1+math.cos(math.pi*i/EXTRA)))
            opt.param_groups[0]["lr"]=eta
            opt.step()
            values=torch.stack([total.detach(),base_loss.detach(),dyn.detach(),norm]).tolist()
            check(np.isfinite(values).all() and min(values)>0,"invalid update")
            if log:
                log.write(json.dumps(dict(step=i,loss=values,draw=idx,lr=eta),allow_nan=False)+"\n")
            if i<=3 or i%60==0:
                print("DYNAMICS",i,values,round(time.monotonic()-start,1),
                      round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
                if log:
                    log.flush()
    finally:
        if log:
            log.close()
    change={k:float((v.detach()-model_before[k]).abs().max()) for k,v in model.named_parameters()}
    check(all(np.isfinite(v) and v>0 for v in change.values()),"no change")
    if not run:
        write(dry,conf)
        return
    path=folder/"local.npz"
    ckpt=snapshot(path,model)
    other=restore(path,"cuda")
    check(all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items()),"reload drift")
    check(torch.equal(loss(batch,model.eval(),data)[0],loss(batch,other,data)[0]),"replay drift")
    write(folder/"verified.json",dict(**conf,sha256=ckpt,log=sha256(folder/"log.jsonl"),change=change,
          exact=True,exposure=len(seen),draws=sum(seen.values()),seconds=time.monotonic()-start))
    print("VERIFIED",seed,ckpt,len(seen))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    train(a.seed,a.run)
