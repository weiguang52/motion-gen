"""Independent, local-only training diagnostics. Not a seated or generalization score."""
from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import torch

from round1.codec import check,decode201, sha256
from round3.compose import VERBS
from round3.metrics import geodesic
from round3.protocol import PACK, load_json, write
from round5.text import word_features
from round5.diagnose import aggregate, inspect
from round7.data import root as prior
from round7.learn import SEEDS
from .episode import weights
from .data import root
from round7.protocol import cadence
from round7.exposure import describe


# These are the existing convolution layers, no per-gesture parameters.
def rates(net, n):
    original=[a.mix.dilation[0] for a in net.blocks]
    check(all(a.mix.kernel_size==(5,) for a in net.blocks),"changed receptive field")
    # Symmetric maximal contraction, integer spacings, no expansion.
    for step in range(1000,-1,-1):
        ds=[max(1,round(d*step/1000.)) for d in original]
        if 1+4*sum(ds)<=n:
            return ds
    raise ValueError("shorter than smallest local receptive field")


@torch.inference_mode()
def test(net,variant,frames):
    # Held noise, training captions only. The absent side at neutral T-pose
    # would confound directional measurements. Use the same relaxed opposite
    # arm in both conditions, and report these synthetic diagnostics separately.
    base=prior()/"teacher"
    captions=load_json(base/"manifest.json")["captions"]
    lang=np.load(base/"language.npy",allow_pickle=False)
    items=[(k,"A person "+v+".") for k,verbs in sorted(VERBS.items()) for v in verbs]
    device=net.keys.device
    g=torch.Generator(device="cpu").manual_seed(215501)
    count=len(items)*24
    stats=Path(os.environ["HYROOT"])/"stats"
    mu,std=[np.load(stats/p,allow_pickle=False).reshape(-1)[75:135] for p in ("Mean.npy","Std.npy")]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    text=np.stack([lang[captions.index(p)] for _,p in items])
    lexical=np.stack([word_features(p) for _,p in items])
    inputs=[torch.as_tensor(a,dtype=torch.float32,device=device).repeat_interleave(24,dim=0)
            for a in (text,lexical)]
    names=[k for k,_ in items for _ in range(24)]
    lengths=np.full(count,frames)
    noise=torch.randn(count,180,60,generator=g)
    noise[:,:frames]-=.65*noise[:,:frames].mean(1,keepdim=True)
    if variant=="contract":
        for block,k in zip(net.blocks,rates(net,frames)):
            block.mix.dilation=(k,)
            block.mix.padding=(2*k,)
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
    return dict(cases=len(speeds), local_hits=sum(v.get("exact",v["raw"]) for v in outcomes.values()),
                actions=outcomes,clap=describe(claps),over740=sum(v>740 for v in speeds),
                speed=np.percentile(speeds,[50,95,100]).tolist())


def main():
    torch.set_num_threads(2)
    pairs={}
    for seed in SEEDS:
        for length in (60,75,84):
            for mode in ("centered","contract"):
                net=weights(seed,"cpu")[0]
                v=test(net,mode,length)
                a={k:b.get("exact",b["raw"]) for k,b in v["actions"].items()}
                summary=dict(hit=v["local_hits"],side=sum(y for k,y in a.items() if k.endswith(("_l","_r"))),
                   wave=a["wave_l"]+a["wave_r"],repeat=v["clap"]["repeat"],fast=v["over740"])
                print(seed,length,mode,summary,flush=True)
                pairs[f"{seed}_{length}_{mode}"]=dict(result=v,counts=summary)
    report={}
    for mode in ("centered","contract"):
        report[mode]={k:sum(v["counts"][k] for tag,v in pairs.items() if tag.endswith(mode))
                      for k in summary}
    a,b=report["centered"],report["contract"]
    ok=all(b[k]>a[k] for k in ("hit","side","wave")) and b["repeat"]>=a["repeat"] and b["fast"]<=a["fast"]
    print("GATE",ok,report)
    write(root()/"receptive.json",dict(rows=pairs,sums=report,gate=ok,source=sha256(Path(__file__))))


if __name__=="__main__":
    main()
