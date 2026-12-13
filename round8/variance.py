"""Train-only check of receptive-field variance. No serving code imports this module."""
from collections import Counter
from pathlib import Path
import os

import numpy as np
import torch

from round1.codec import check,decode201,sha256
from round3.compose import VERBS
from round3.metrics import geodesic
from round3.protocol import PACK,load_json,write
from round5.text import word_features
from round5.diagnose import aggregate,inspect
from round7.data import root as prior
from round7.learn import SEEDS
from round7.protocol import cadence
from .episode import weights
from .data import root


def width(net):
    conv=[b.mix for b in net.blocks]
    check(all(b.stride==(1,) for b in conv),"non-unit spacing")
    return 1+sum((b.kernel_size[0]-1)*b.dilation[0] for b in conv)


def adjust(x,n,span):
    check(0<n<=x.shape[1] and span>0,"invalid window")
    if n>=span:
        return x
    y=x.clone()
    y[:,:n]*=(n/span)**.5
    return y


@torch.inference_mode()
def sample(net,n,variant):
    loc=prior()/"teacher"
    names=load_json(loc/"manifest.json")["captions"]
    lang=np.load(loc/"language.npy",allow_pickle=False)
    pairs=[(k,"A person "+v+".") for k,verbs in sorted(VERBS.items()) for v in verbs]
    acts=[k for k,_ in pairs for _ in range(24)]
    check(len(acts)==480 and width(net)==89,"wrong local experiment")
    stats=Path(os.environ["HYROOT"])/"stats"
    mu,std=[np.load(stats/p,allow_pickle=False).reshape(-1)[75:135] for p in ("Mean.npy","Std.npy")]
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    texts=[lang[names.index(p)] for _,p in pairs]
    tokens=[word_features(p) for _,p in pairs]
    inputs=[torch.tensor(np.stack(a),dtype=torch.float32).repeat_interleave(24,dim=0)
            for a in (texts,tokens)]
    gen=torch.Generator(device="cpu").manual_seed(628133)
    noise=torch.randn(len(acts),180,60,generator=gen)
    if variant!="initial":
        noise[:,:n]-=.65*noise[:,:n].mean(1,keepdim=True)
    if variant=="scaled":
        noise=adjust(noise,n,width(net))
    counts=Counter()
    scores=[]
    for i in range(0,len(acts),30):
        part=slice(i,i+30)
        context,m,_=net.encode(*(a[part] for a in inputs))
        valid=(torch.arange(180)<n)[None].expand(30,-1)
        x=noise[part]
        for j in range(16):
            t=torch.full((len(x),),j/16.)
            x=x+net(x,t,context,m,valid)/16.
        z=np.zeros((len(x),n,201),np.float32)
        z[:,:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        active=m.repeat_interleave(6,-1).numpy()>.5
        z[:,:,75:135]=np.where(active[:,None],x[:,:n].numpy()*std+mu,mu)
        for k,y in zip(acts[part],z):
            single=aggregate([inspect(y,0,rig,k)])
            hit=int(single.get("exact",single["raw"]))
            counts["hit"]+=hit
            counts["side"]+=hit*int(k.endswith(("_l","_r")))
            counts["wave"]+=hit*int(k in ("wave_l","wave_r"))
            c=decode201(y,rig)
            q=c["pose_mats"]
            top=float(30*geodesic(q[1:],q[:-1]).max())
            repeat=False
            if k=="clap":
                repeat=cadence(c["joints"],q)["closures"]>=2
            counts["repeat"]+=int(repeat)
            counts["fast"]+=int(top>740.)
            scores.append([k,hit,top,repeat])
    return dict(cases=scores,counts=dict(counts))


def accepted(a,b):
    return (all(b[k]>a[k] for k in ("hit","side","wave"))
            and b["repeat"]>=a["repeat"] and b["fast"]<=a["fast"])


def main():
    torch.set_num_threads(2)
    cases={}
    report={}
    byseed={}
    for seed in SEEDS:
        net=weights(seed,"cpu")[0]
        for n in (60,75,84):
            for mode in ("initial","centered","scaled"):
                data=sample(net,n,mode)
                cases[f"{seed}_{n}_{mode}"]=data
                report.setdefault(mode,Counter()).update(data["counts"])
                byseed.setdefault(str(seed),Counter())[mode]+=data["counts"]["wave"]
                print(seed,n,mode,data["counts"],flush=True)
    ok=(accepted(report["centered"],report["scaled"])
        and all(x["scaled"]>=x["centered"] for x in byseed.values()))
    print("GATE",ok,report,byseed,flush=True)
    write(root()/"variance.json",dict(rows=cases,sums=report,waves=byseed,
        gate=ok,source=sha256(Path(__file__)),seed=628133))


if __name__=="__main__":
    main()
