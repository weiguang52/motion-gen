"""Independent, local-only training diagnostics. Not a seated or generalization score."""
from collections import defaultdict
from pathlib import Path
import argparse
import os

import numpy as np
import torch

from round1.codec import check, decode201, sha256
from round3.compose import VERBS
from round3.metrics import geodesic
from round3.protocol import PACK, load_json, write
from round5.text import word_features
from round5.diagnose import aggregate, inspect
from .data import root
from .learn import weights, SEEDS
from .protocol import cadence
from .exposure import describe


@torch.inference_mode()
def test(net):
    # Held noise, training captions only. The absent side at neutral T-pose
    # would confound directional measurements. Use the same relaxed opposite
    # arm in both conditions, and report these synthetic diagnostics separately.
    base=root()/"teacher"
    captions=load_json(base/"manifest.json")["captions"]
    lang=np.load(base/"language.npy",allow_pickle=False)
    items=[(k,"A person "+v+".") for k,verbs in sorted(VERBS.items()) for v in verbs]
    device=net.keys.device
    g=torch.Generator(device="cpu").manual_seed(713517)
    count=len(items)*18
    stats=Path(os.environ["HYROOT"])/"stats"
    mu,std=[np.load(stats/p,allow_pickle=False).reshape(-1)[75:135] for p in ("Mean.npy","Std.npy")]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    text=np.stack([lang[captions.index(p)] for _,p in items])
    lexical=np.stack([word_features(p) for _,p in items])
    inputs=[torch.as_tensor(a,dtype=torch.float32,device=device).repeat_interleave(18,dim=0)
            for a in (text,lexical)]
    names=[k for k,_ in items for _ in range(18)]
    lengths=np.tile([75,90,180],count//3)
    noise=torch.randn(count,180,60,generator=g)
    values=defaultdict(list)
    claps=[]
    speeds=[]
    for start in range(0,count,30):
        block=slice(start,start+30)
        n=lengths[block]
        ctx,m,_=net.encode(*(a[block] for a in inputs))
        valid=torch.arange(180,device=device)[None]<torch.tensor(n,device=device)[:,None]
        x=noise[block].to(device)
        for i in range(16):
            t=torch.full((len(x),),i/16,device=device)
            x=x+net(x,t,ctx,m,valid)/16.
        base_pose=np.zeros((len(x),180,201),np.float32)
        base_pose[:,:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        obs=m.repeat_interleave(6,-1).cpu().numpy()>.5
        # Only the active side is probed. The unobserved side stays relaxed.
        base_pose[:,:,75:135]=np.where(obs[:,None],x.cpu().numpy()*std+mu,mu)
        for key,k,motion in zip(names[block],n,base_pose):
            y=motion[:k]
            values[key].append(inspect(y,0,rig,key))
            c=decode201(y,rig)
            q=c["pose_mats"]
            speeds.append(float(30*geodesic(q[1:],q[:-1]).max()))
            if key=="clap":
                claps.append(cadence(c["joints"],q))
    outcomes={k:aggregate(v) for k,v in values.items()}
    return dict(cases=count, local_hits=sum(v.get("exact",v["raw"]) for v in outcomes.values()),
                actions=outcomes,clap=describe(claps),over740=sum(v>740 for v in speeds),
                speed=np.percentile(speeds,[50,95,100]).tolist())


def checks(ref,trial,real):
    # A research heuristic recorded before training. Never select individual
    # seeds, prompts, intervals or test cases at generation time.
    def error(x):
        v=x["clap"]["intervals_s"]
        return abs(v[1]-real["intervals_s"][1]) if v else float("inf")
    return dict(hits=trial["local_hits"]>=ref["local_hits"],
                frequency=error(trial)<error(ref),
                excursion=bool(trial["clap"]["excursion_cm"] and real["excursion_cm"][0]<=
                               trial["clap"]["excursion_cm"][1]<=real["excursion_cm"][2]),
                repeated=trial["clap"]["repeat"]>=ref["clap"]["repeat"]-2,
                speed=trial["over740"]<=ref["over740"]+2)


def run(variant):
    torch.set_num_threads(4)
    base=root()/"kinetic_train"
    base.mkdir(exist_ok=True)
    from .audit import real_stats
    real=real_stats()["clap"]["real"]
    for seed in SEEDS:
        f=base/f"{variant}_{seed}.json"
        if variant=="initial":
            model,meta=weights(seed,"cpu")
        else:
            from .kinetic import verified
            model,meta=verified(seed,"cpu")
        scores=test(model)
        state=dict(results=scores,checkpoint=meta["sha256"],source=sha256(Path(__file__)),real=real)
        if variant!="initial":
            first=load_json(base/f"initial_{seed}.json")
            check(first["source"]==state["source"] and first["checkpoint"]==meta["original"],
                  "different reference")
            state["checks"]=checks(first["results"],scores,real)
        print(variant,seed,scores["local_hits"],scores["over740"],scores["clap"],
              state.get("checks"),flush=True)
        write(f,state)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("variant",choices=("initial","kinetic"))
    run(p.parse_args().variant)
