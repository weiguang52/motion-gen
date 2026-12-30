"""Train a temporal adapter on real donor motion and vanilla Lite rollouts."""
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
from round5.clean import digest
from round6.train import snapshot
from .bank import Corpus
from .natural import NaturalFlow
from .data import root

UPDATES = 3600
LR = .00065
SEEDS = (20261213, 20261214)


def recipe():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in
            ("natural","learn","data","bank","teacher")}


def loss(batch, net, data):
    x, noise, clean, t, sentence, lexical, mask, valid, use = batch
    ctx = net.encode(sentence,lexical)[0]
    v = net(x,t,ctx,mask,valid)
    residual = v-(clean-noise)
    def average(values,m):
        a = torch.where(m,values,0.).sum((1,2))
        return (a/m.sum((1,2)).clamp_min(1)).mean()
    flow = average(residual.square(),use)
    # Compare ordered local poses and displacements at several natural time scales.
    # No resampling to extrema, action switches, thresholds or generated clocks.
    err = residual * (1.-t[:,None,None])*data.std * 4.
    physical = average(err.square(),use)
    motion = 0.
    for lag in (1,4,10):
        change = err[:,lag:]-err[:,:-lag]
        motion = motion+average(change.square(),use[:,lag:] & use[:,:-lag])/lag**.5
    main = flow+.26*physical+.14*motion
    return main, torch.stack([flow,physical,motion]).detach()


def restore(path, device):
    with np.load(path,allow_pickle=False) as arrays:
        net = NaturalFlow(len(arrays["keys"]))
        net.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files},strict=True)
    return net.to(device).eval()


def weights(seed, device="cuda"):
    base = root()/str(seed)
    meta = load_json(base/"verified.json")
    f = base/f"natural_{UPDATES}.npz"
    check(seed in SEEDS and meta["seed"] == seed and meta["steps"]==UPDATES
          and meta["reload_exact"] and meta["recipe"]==recipe() and meta["sha256"]==sha256(f)
          and meta["log"]==sha256(base/"train.jsonl")
          and meta["corpus"]["teacher"]==sha256(root()/"teacher/manifest.json")
          and meta["corpus"]["source"]==sha256(root()/"supplement/manifest.json"),
          "unverified temporal model")
    return restore(f,device),meta

def main(seed, run):
    init()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed+1)
    net = NaturalFlow(len(load_json(root()/"teacher/manifest.json")["captions"])).cuda()
    data = Corpus(net)
    initial = {k:v.detach().clone() for k,v in net.named_parameters()}
    opt = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=True)
    conf = dict(seed=seed, recipe=recipe(), corpus=data.summary, steps=UPDATES,
                global_batch=48, lr=LR, parameters=sum(p.numel() for p in net.parameters()))
    probe = root()/("preflight_"+str(seed)+".json")
    store = root()/str(seed)
    check(not store.exists(), "new directory required")
    if run:
        check(conf==load_json(probe),"load check changed")
        store.mkdir()
        write(store/"settings.json",conf)
    steps = UPDATES if run else 3
    seen = Counter()
    checkpoints = {}
    start = time.monotonic()
    log = open(store/"train.jsonl","x") if run else None
    try:
        for step in range(1,steps+1):
            batch, picked = data.batch(rng,gen)
            seen.update(picked)
            opt.zero_grad(set_to_none=True)
            objective,terms = loss(batch,net,data)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            eta = LR*min(1.,step/120.)*(.15+.85*.5*(1+math.cos(math.pi*step/UPDATES)))
            opt.param_groups[0]["lr"] = eta
            opt.step()
            info = torch.cat([objective.detach().view(1),norm.view(1),terms]).cpu().tolist()
            check(np.isfinite(info).all() and info[1]>0,"invalid update")
            if run:
                log.write(json.dumps(dict(step=step,draw=picked,loss=info[0],grad=info[1],
                                           terms=info[2:],lr=eta),allow_nan=False)+"\n")
                if step%1200==0:
                    checkpoints[str(step)] = snapshot(store/f"natural_{step}.npz",net)
            if step==1 or step%200==0:
                print("UPDATE",step,info,eta,round(time.monotonic()-start,2),flush=True)
                if log:
                    log.flush()
    finally:
        if log:
            log.close()
    change = {k:float((v.detach()-initial[k]).abs().max()) for k,v in net.named_parameters()}
    check(all(np.isfinite(v) and v>0 for v in change.values()),"unchanged weight")
    if not run:
        write(probe,conf)
        print("PREFLIGHT",conf)
        return
    check(len(seen)==len(data.rows) and sum(seen.values())==steps*48,"missing train examples")
    other = restore(store/f"natural_{steps}.npz","cuda")
    check(all(torch.equal(v,other.state_dict()[k]) for k,v in net.state_dict().items()),
          "snapshot mismatch")
    check(torch.equal(loss(batch,other,data)[0],loss(batch,net.eval(),data)[0]),"replay mismatch")
    verify = dict(**conf,checkpoint=checkpoints, sha256=checkpoints[str(steps)], change=change,
                  reload_exact=True,exposure=len(seen),draws=sum(seen.values()),
                  log=sha256(store/"train.jsonl"),seconds=time.monotonic()-start)
    write(store/"verified.json",verify)
    print("VERIFIED",seed,len(seen),verify["sha256"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--run",action="store_true")
    args = p.parse_args()
    main(args.seed,args.run)
