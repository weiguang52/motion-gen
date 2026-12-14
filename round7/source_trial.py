"""Why do the main head axes fail? A same-step paired intervention on training sources."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from round1.codec import check,sha256
from round3.compose import VERBS
from round3.protocol import PACK,load_json,write
from round4.baselines import init
from round5.diagnose import aggregate,inspect
from round6.train import snapshot
from .bank import records,Corpus
from .data import root
from .learn import weights,loss,restore,SEEDS
from .probe import test

STEPS=300
ARM=("replay","donors")


def evidence():
    """Axes are a diagnostic on the approved neck and head, never a training filter."""
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    pose=defaultdict(list)
    for sid,local,mask,phrase,ori,key in records()[0]:
        if key not in ("nod","shake"):
            continue
        x=np.zeros((len(local),201),np.float32)
        x[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        allowed=np.repeat(mask.astype(bool),6)
        x[:,75:135]=np.where(allowed,local,x[:,75:135])
        s=inspect(x,0,rig,key)
        s["opposite"]=inspect(x,0,rig,"nod" if key=="shake" else "shake")["raw"]
        pose[ori+"_"+key].append(s)
    return {k:aggregate(v) for k,v in pose.items()}


class Matched:
    """Consume the original RNG identically. Only a designated teacher slot can differ."""
    def __init__(self,data,seed,arm):
        self.rand=np.random.default_rng(seed+91)
        self.other=np.random.default_rng(seed+92)
        self.change=arm=="donors"
        self.labels={id(data.bins["paired",k]):k for k in VERBS}
        self.bins=data.bins
        self.prev=None

    def choice(self,a,*args,**kw):
        value=self.rand.choice(a,*args,**kw)
        key=self.labels.get(id(a))
        if key is not None:
            pool=self.bins["real",key]
            check(self.prev[0] is pool and len(self.prev[1])==3,"unmatched block")
            usable=[v for v in pool if v not in self.prev[1]]
            check(bool(usable),"not enough real donors")
            replacement=self.other.choice(usable)
            if self.change:
                value=replacement
        self.prev=(a,value)
        return value


def recipe():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in ("source_trial","probe")}


def train(seed,arm,run):
    init()
    base=root()/"source_trial"
    base.mkdir(exist_ok=True)
    net,parent=weights(seed)
    net.train()
    data=Corpus(net)
    check(data.summary==parent["corpus"] and len(VERBS)==10,"changed sources")
    d=base/(arm+"_"+str(seed))
    conf=dict(seed=seed,arm=arm,steps=STEPS,start=parent["sha256"],source=recipe(),
              corpus=parent["corpus"],batch=48,lr=.00015)
    pre=d.with_suffix(".json")
    check(not d.exists(),"trial exists")
    if run:
        check(load_json(pre)==conf,"missing load check")
        d.mkdir()
    sampler=Matched(data,seed,arm)
    gen=torch.Generator(device="cuda").manual_seed(seed+96)
    opt=torch.optim.AdamW(net.parameters(),lr=conf["lr"],weight_decay=.01,fused=True)
    control=base/("replay_"+str(seed))/"batches.json"
    ref=load_json(control) if run and arm=="donors" else None
    old={k:v.detach().clone() for k,v in net.named_parameters()}
    runlog=[]
    k=[i for i in range(48) if i>=40 or i%4!=3]
    seen=Counter()
    for i in range(1,1+(STEPS if run else 3)):
        batch,ids=data.batch(sampler,gen)
        digest=hashlib.sha256()
        for x in batch:
            digest.update(x[k].cpu().contiguous().numpy().tobytes())
        digest.update(batch[1].cpu().contiguous().numpy().tobytes())
        if ref is not None:
            reference=ref[i-1]
            diff=[j for j in range(48) if reference["ids"][j]!=ids[j]]
            check(diff==list(range(3,40,4)) and digest.hexdigest()==reference["hash"],"unmatched arm")
        seen.update(ids)
        opt.zero_grad(set_to_none=True)
        objective,terms=loss(batch,net,data)
        objective.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        eta=conf["lr"]*min(1.,i/20.)*(.2+.8*.5*(1+math.cos(math.pi*i/STEPS)))
        opt.param_groups[0]["lr"]=eta
        opt.step()
        val=torch.stack([objective.detach(),norm]).tolist()
        check(np.isfinite(val).all() and min(val)>0,"gradient")
        runlog.append(dict(ids=ids,hash=digest.hexdigest(),metrics=val,lr=eta))
        if i%100==0:
            print("SOURCE",arm,seed,i,val,flush=True)
    check(all(torch.isfinite(v).all() and not torch.equal(v.detach(),old[k])
              for k,v in net.named_parameters()),"bad update")
    if not run:
        write(pre,conf)
        print("LOAD",seed,arm,flush=True)
        return
    write(d/"batches.json",runlog)
    f=d/"local.npz"
    ckpt=snapshot(f,net)
    other=restore(f,"cuda")
    check(all(torch.equal(x,other.state_dict()[k]) for k,x in net.state_dict().items()),"reload")
    write(d/"verified.json",dict(**conf,sha256=ckpt,log=sha256(d/"batches.json"),
                                 observed=len(seen),draws=sum(seen.values()),matched=ref is not None))

def compare():
    torch.set_num_threads(4)
    base=root()/"source_trial"
    axes=evidence()
    out={}
    def heads(r):
        return sum(r["actions"][key]["raw"] for key in ("nod","shake"))
    for seed in SEEDS:
        _,parent=weights(seed,"cpu")
        prior=load_json(root()/"kinetic_train"/f"initial_{seed}.json")
        check(prior["checkpoint"]==parent["sha256"] and prior["source"]==recipe()["probe"],"probe")
        data={}
        for arm in ARM:
            d=base/(arm+"_"+str(seed))
            m=load_json(d/"verified.json")
            check(m["source"]==recipe() and m["sha256"]==sha256(d/"local.npz") and
                  m["steps"]==STEPS and m["start"]==parent["sha256"] and
                  m["log"]==sha256(d/"batches.json") and m["matched"]==(arm=="donors"),
                  "invalid control")
            actual=test(restore(d/"local.npz","cpu"))
            data[arm]=actual
            print(seed,arm,actual["local_hits"],heads(actual),actual["over740"],actual["clap"],flush=True)
        a,b=data["replay"],data["donors"]
        checks=dict(local=b["local_hits"]>=max(a["local_hits"],prior["results"]["local_hits"]),
                    heads=heads(b)>=heads(a)+3,
                    fast=b["over740"]<=a["over740"]+2,
                    repeat=b["clap"]["repeat"]>=a["clap"]["repeat"]-2)
        out[str(seed)]=dict(**data,checks=checks)
        print(seed,checks,flush=True)
    write(base/"summary.json",dict(seeds=out,axis=axes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("load","run","compare"))
    a=p.parse_args()
    if a.mode=="compare":
        compare()
    else:
        for s in SEEDS:
            for arm in ARM:
                train(s,arm,a.mode=="run")
