"""Paired retention trial. Learn the change, retain velocities on unchanged regions."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round4.baselines import init
from round4.geometry import matrices
from round6.train import snapshot
from round7.learn import loss,SEEDS,restore
from round8.episode import weights as teacher,signature
from .data import root
from .windows import Corpus
from .cycles import dynamics,distance
from .train import weights as current,collect,recipe
from .shape import head_model

STEPS=480
LR=5.5e-5


def settings():
    return dict(**recipe(),guard=sha256(Path(__file__)))


def anatomy(x,m,valid,r):
    # Only the observed arm contributes, evaluated relative to a fixed
    # neutral chest and skull. Use a line of smooth palm samples for training,
    # verify the full deforming mesh separately in the service.
    q=matrices(x.unflatten(-1,(10,6)))
    a=q[:,:,1:3]
    b=a@q[:,:,4:6]
    c=b@q[:,:,6:8]
    h=c@q[:,:,8:10]
    def mv(g,v):
        return (g@v[...,None]).squeeze(-1)
    wrist=(r[13:15]+mv(a,r[16:18]-r[13:15])+mv(b,r[18:20]-r[16:18])+mv(c,r[20:22]-r[18:20]))
    arm=wrist-r[15]
    normal=arm.clone()
    normal[...,1]-=.052
    ray=h[...,0]*x.new_tensor([[1.],[-1.]])
    distances=torch.stack([(normal+v*ray).norm(dim=-1) for v in (.075,.125,.169)])
    keep=valid[...,None]*m[:,None,1:3]
    clearance=(.135-distances).relu()
    barrier=(clearance.square().sum(0)*keep).amax(1).sum(-1)/.055**2
    return barrier.mean()


def regularized(net,frozen,batch,data):
    n=data.n
    m=batch[6][:n]
    dev=m.device
    group=torch.arange(n//4,device=dev)
    tier=torch.as_tensor(data.rand.choice(4,len(group),p=[.39,.26,.08,.27]),device=dev)
    duration=torch.as_tensor([75,90,120,180],device=dev)[tier].repeat_interleave(4)
    ok=torch.arange(180,device=dev)[None]<duration[:,None]
    ii=data.phrases[:n]
    text=(data.text[ii],data.lexical[ii],data.cover[ii])
    ctx,parts,trust=data.evidence(net,*text)
    a=.65*((180-duration)/90.).clamp(0.,1.)
    conf=(parts*trust).repeat_interleave(6,-1)
    x=batch[1][:n]
    x=x-((x*ok[...,None]).sum(1)/duration[:,None])[:,None]*(a[:,None,None]*conf[:,None])
    with torch.no_grad():
        old=data.evidence(frozen,*text)[0]
    # Coverage is computed from the delta masks, not from the language.
    protect=(m*data.untouched).repeat_interleave(6,-1)
    active=(protect[:,None]*ok[:,:,None]).bool()
    denom=active.sum().clamp_min(1)
    preserve=[]
    for i in range(16):
        with torch.set_grad_enabled(i>=9):
            t=torch.full((n,),i/16.,device=dev)
            v=net(x,t,ctx,parts,ok)
            if i>=9:
                with torch.no_grad():
                    ref=frozen(x.detach(),t,old,parts,ok)
                preserve.append(torch.where(active,(v-ref).square(),0.).sum()/denom)
            x=x+v/16.
    clean=x*data.std+data.mu
    def order(y):
        return y.unflatten(0,(-1,4)).sort(1).values.flatten(0,1)
    y,use=signature(clean,m,ok,data.rest)
    robust=((order(y)-data.anchor).square()+.09**2).sqrt()-.09
    old_loss=((robust*use[:,None]).sum(-1)/use.sum(-1,keepdim=True).clamp_min(1)).mean()
    obs,_=dynamics(clean,m,ok,data.rest)
    ref=data.ref[tier,group].flatten(0,1).clone()
    scale,w=[v[tier,group].repeat_interleave(4,0) for v in (data.scale,data.weight)]
    # Match frequent, well-supported changes to the upper middle of
    # measured returns. Never stipulate timing or periodicity.
    ref[:,:2]=torch.lerp(ref[:,:2],ref[:,:2].unflatten(0,(-1,4)).amax(1).repeat_interleave(4,0),.60)
    dyn=distance(order(obs),ref,scale,w)
    return old_loss,dyn,torch.stack(preserve).mean(),anatomy(clean,m,ok,data.rig)


def weights(seed,device="cuda",stage="guard"):
    if stage!="guard":
        return current(seed,device,stage)
    parent=current(seed,"cpu")[1]
    d=root()/"guard"/str(seed)
    r=load_json(d/"verified.json")
    f=d/"flow.npz"
    check(r["code"]==settings() and r["start"]==parent["sha256"] and r["seed"]==seed
          and r["steps"]==STEPS and r["log"]==sha256(d/"updates.jsonl")
          and sha256(f)==r["sha256"] and r["replayed"],"invalid retained flow")
    return restore(f,device),r


def train(seed,run):
    init()
    net,parent=current(seed)
    idle,origin=teacher(seed)
    idle.requires_grad_(False)
    data=Corpus(net,seed+9111)
    check(parent["corpus"]==data.summary,"corpus mismatch")
    collect(data)
    data.untouched=(data.mask[data.previous:].sum(0)==0).float()
    data.rig=torch.as_tensor(head_model()[0],device=data.data.device)
    net.train()
    folder=root()/"guard"
    folder.mkdir(exist_ok=True)
    d=folder/str(seed)
    spec=dict(code=settings(),seed=seed,lr=LR,start=parent["sha256"],steps=STEPS,
              teacher=origin["sha256"],batch=data.b,corpus=data.summary,
              coefficients=[1.,.49,1.00,4.2,.22],untouched=data.untouched.tolist())
    gate=folder/f"load_{seed}.json"
    check(not d.exists(),"guard stage exists")
    if run:
        check(load_json(gate)==spec,"dry run mismatch")
        d.mkdir()
        write(d/"settings.json",spec)
    optim=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    before={k:p.detach().clone() for k,p in net.named_parameters()}
    gen=torch.Generator(device="cuda").manual_seed(seed+9112)
    seen,counts=Counter(),Counter()
    start=time.monotonic()
    log=open(d/"updates.jsonl","x") if run else None
    try:
        for i in range(1,(STEPS if run else 3)+1):
            batch,pick=data.batch(gen)
            ids=torch.as_tensor(pick,device=data.data.device)
            data.phrases=data.lookup[ids,torch.randint(0,2,ids.shape,device=ids.device,generator=gen)]
            seen.update(pick)
            counts.update("short" if j>=data.previous else data.origins[j] for j in pick)
            optim.zero_grad(set_to_none=True)
            terms=[loss(batch,net,data)[0],*regularized(net,idle,batch,data)]
            total=sum(s*v for s,v in zip(spec["coefficients"],terms))
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            eta=LR*min(i/28.,1.)*(.2+.4*(1.+math.cos(i*math.pi/STEPS)))
            optim.param_groups[0]["lr"]=eta
            optim.step()
            v=torch.stack([total,*terms,norm]).detach().cpu().tolist()
            check(np.isfinite(v).all() and min(v)>=0. and v[-1]>0.,"invalid update")
            if log:
                log.write(json.dumps(dict(step=i,terms=v,lr=eta,ids=pick,bins=data.last[0],offsets=data.last[1]),
                                    allow_nan=False)+"\n")
            if i%80==0 or i<=3:
                print("PRESERVE",seed,i,[round(j,5) for j in v],round(time.monotonic()-start,2),flush=True)
                if log:log.flush()
    finally:
        if log:log.close()
    check(all(torch.isfinite(p).all() and not torch.equal(p,before[k])
              for k,p in net.named_parameters()),"missing update")
    if not run:
        write(gate,spec)
        print("LOADED",seed,flush=True)
        return
    check(sum(counts.values())==STEPS*data.b and all(i in seen for i,f in enumerate(data.origins)
                    if f=="real"),"insufficient supervision")
    f=d/"flow.npz"
    h=snapshot(f,net)
    clone=restore(f,"cuda")
    check(all(torch.equal(x,clone.state_dict()[k]) for k,x in net.state_dict().items()) and
          torch.equal(loss(batch,net.eval(),data)[0],loss(batch,clone,data)[0]),"restore drift")
    write(d/"verified.json",dict(**spec,sha256=h,log=sha256(d/"updates.jsonl"),
          families=counts,observed=len(seen),replayed=True,seconds=time.monotonic()-start))
    print("VERIFIED",seed,h,counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    train(a.seed,a.run)
