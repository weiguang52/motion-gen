"""Independent, local-only training diagnostics. Not a seated or generalization score."""
from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import torch

from round1.codec import decode201, sha256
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


@torch.inference_mode()
def test(net,variant):
    # Held noise, training captions only. The absent side at neutral T-pose
    # would confound directional measurements. Use the same relaxed opposite
    # arm in both conditions, and report these synthetic diagnostics separately.
    base=prior()/"teacher"
    captions=load_json(base/"manifest.json")["captions"]
    lang=np.load(base/"language.npy",allow_pickle=False)
    items=[(k,"A person "+v+".") for k,verbs in sorted(VERBS.items()) for v in verbs]
    device=net.keys.device
    g=torch.Generator(device="cpu").manual_seed(786121)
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
    for n in (75,90,180):
        view=noise[lengths==n,:n]
        if n<=90:
            xx=torch.linspace(-1.,1.,n)[None,:,None]
            if variant=='balanced':
                view=view-.65*view.mean(1,keepdim=True)
            if variant=='trend':
                view=view-.60*(view*xx).mean(1,keepdim=True)*xx/xx.square().mean()
            if variant=='energy':
                ft=torch.fft.rfft(view,dim=1,norm="ortho")
                view=torch.fft.irfft(ft/ft.abs().clamp_min(.03),n=n,dim=1,norm="ortho")
            if variant=='half':
                ft=torch.fft.rfft(view,dim=1,norm="ortho")
                view=torch.fft.irfft(ft/ft.abs().clamp_min(.03)**.5,n=n,dim=1,norm="ortho")
            if variant=='cool':
                view=.87*view
        noise[lengths==n,:n]=view
    if 'dilate' in variant:
        ds=[1,2,3,6,3,2,1] if variant=='dilate' else [1,1,3,5,3,1,1]
        for block,k in zip(net.blocks,ds):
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
            if k==180:
                continue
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


def run():
    # Local training sentences only. Every ablation reloads identical weights.
    # Dilations here are diagnostic changes to the prior, not deployed options.
    torch.set_num_threads(2)
    results={}
    for mode in ("control","balanced","trend","energy","half","cool","dilate","dilate2"):
        for seed in SEEDS:
            model=weights(seed,"cpu")[0]
            v=test(model,mode)
            a={k:b.get("exact",b["raw"]) for k,b in v["actions"].items()}
            side=sum(y for x,y in a.items() if x.endswith(("_l","_r")))
            row=dict(score=v,side=side,actions=a)
            results.setdefault(mode,{})[str(seed)]=row
            print(mode,seed,v["local_hits"],'LR',a["wave_l"],a["wave_r"],'side',side,
                  'head',a["shake"],a["nod"],'clap',v["clap"]["repeat"],
                  round(v["clap"]["excursion_cm"][1],2),'speed',v["over740"],flush=True)
    write(root()/"local_priors.json",dict(source=sha256(Path(__file__)),results=results))


if __name__=="__main__":
    run()
