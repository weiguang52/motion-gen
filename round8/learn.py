"""Two fixed-seed warm starts. Save every change under U, never over the R7 parameters."""
import argparse
from collections import Counter
import json,math,time
from pathlib import Path

import numpy as np
import torch

from round1.codec import check,sha256
from round3.protocol import write,load_json
from round4.baselines import init
from round6.train import snapshot
from round7.natural import NaturalFlow
from round7.learn import restore,weights as previous,loss,SEEDS
from .bank import Corpus
from .data import root

STEPS=720
LR=.00016


def recipe():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in ("quality","data","bank","learn")}


def weights(seed,device="cuda"):
    d=root()/"calibrated"/str(seed)
    ref=load_json(d/"verified.json")
    path=d/"flow.npz"
    _,parent=previous(seed,"cpu")
    check(ref["start"]==parent["sha256"] and ref["code"]==recipe() and
          ref["log"]==sha256(d/"updates.jsonl") and ref["sha256"]==sha256(path) and
          ref["agreement"]==sha256(root()/"agreement.json") and ref["steps"]==STEPS
          and ref["seed"]==seed and ref["verified"],"unverified adapter")
    return restore(path,device),ref


def initialize(seed):
    old,base=previous(seed)
    net=NaturalFlow(len(old.keys)+2).cuda()
    state={k:v for k,v in old.state_dict().items() if k not in ("keys","parts")}
    status=net.load_state_dict(state,strict=False)
    check(not status.unexpected_keys and set(status.missing_keys)=={"keys","parts"},"warm start")
    data=Corpus(net,seed)
    check(torch.equal(net.keys[:-2],old.keys) and torch.isfinite(net.parts).all(),"changed embedding")
    return net,base,data


def train(seed,run):
    init()
    torch.manual_seed(seed+87)
    net,parent,data=initialize(seed)
    pre=root()/"calibrated"
    pre.mkdir(exist_ok=True)
    dest=pre/str(seed)
    guard=pre/f"load_{seed}.json"
    gen=torch.Generator(device="cuda").manual_seed(seed+2009)
    spec=dict(seed=seed,start=parent["sha256"],steps=STEPS,batch=data.b,lr=LR,code=recipe(),
              corpus=data.summary,agreement=sha256(root()/"agreement.json"))
    check(not dest.exists(),"run exists")
    if run:
        check(spec==load_json(guard),"preflight mismatch")
        dest.mkdir()
        write(dest/"settings.json",spec)
    start=time.monotonic()
    old={k:v.detach().clone() for k,v in net.named_parameters()}
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    seen,counts,exposure=Counter(),Counter(),Counter()
    net.train()
    log=open(dest/"updates.jsonl","x") if run else None
    levels=STEPS if run else 3
    try:
        for step in range(1,levels+1):
            batch,pick=data.batch(gen)
            seen.update(pick)
            counts.update(data.origins[k] for k in pick)
            exposure.update(k for i,k in enumerate(data.keys) if data.origins[pick[4*i+3]]=="paired")
            opt.zero_grad(set_to_none=True)
            total,terms=loss(batch,net,data)
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            lr=LR*min(step/36.,1.)*(.18+.41*(1.+math.cos(step*math.pi/STEPS)))
            opt.param_groups[0]["lr"]=lr
            opt.step()
            v=torch.cat((total[None].detach(),norm[None],terms)).cpu().tolist()
            check(np.isfinite(v).all() and v[1]>0.,"bad gradient")
            if log:
                log.write(json.dumps(dict(step=step,loss=v[0],grad=v[1],terms=v[2:],
                    lr=lr,draws=pick),allow_nan=False)+"\n")
            if step%120==0:
                print("STEP",seed,step,v[:2],lr,flush=True)
                log.flush()
    finally:
        if log:
            log.close()
    change={k:float((old[k]-p).abs().max()) for k,p in net.named_parameters()}
    check(all(np.isfinite(a) and a>0 for a in change.values()),"frozen parameter")
    if not run:
        write(guard,spec)
        print("LOADED",seed,data.summary["probability"],data.b)
        return
    check(sum(counts.values())==STEPS*data.b and all(i in seen for i,f in enumerate(data.origins)
                    if f=="real"),"insufficient coverage")
    f=dest/"flow.npz"
    net.eval()
    h=snapshot(f,net)
    clone=restore(f,"cuda")
    check(all(torch.equal(x,clone.state_dict()[k]) for k,x in net.state_dict().items()) and
          torch.equal(loss(batch,net,data)[0],loss(batch,clone,data)[0]),"replay drift")
    write(dest/"verified.json",dict(**spec,sha256=h,verified=True,observed=len(seen),families=counts,
          teacher_slots=exposure,log=sha256(dest/"updates.jsonl"),change=change,seconds=time.monotonic()-start))
    print("VERIFIED",seed,h,len(seen),counts,exposure)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",choices=SEEDS,type=int,required=True)
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    train(a.seed,a.run)
