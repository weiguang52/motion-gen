"""Training windows selected by observed local motion. No language/verb gates."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from round1.codec import check, sha256
from round3.protocol import PACK, load_json, write
from round5.clean import digest
from round8.bank import Corpus as Old
from round8.data import records as old_records
from round8.quality import kinematics
from .data import root,load_delta

DURATIONS=(75,90,105,120,150,180)


def channels(x,mask,rest):
    q,p=kinematics(x,mask,rest)
    arm=p[:,8:10]-p[:,4:6]
    hand=p[:,8:10]+.10*q[:,8:10,:,1]
    # Include both translation and rotation. Do not include unmeasured arms.
    axis=[.17*q[:,3].reshape(len(x),9)*mask[0]]
    for s in range(2):
        axis.extend([v[:,s]*mask[1+s] for v in (arm,hand,.13*q[:,8:10,:,0])])
    axis.append(np.linalg.norm(p[:,8]-p[:,9],axis=1,keepdims=True)*mask[1]*mask[2])
    return gaussian_filter1d(np.concatenate(axis,axis=1),1.15,axis=0)


def evidence(y,length):
    """Reward signed changes of direction and persistence over multiple scales.

    The statistic is symmetric in time, insensitive to static offsets, and
    has no preferred phase. Pool across features to avoid rewarding
    isolated spikes or a single fast bone. A one-way gesture can still
    receive mass from its sustained travel. Scores apply within a donor.
    """
    check(35<=length<=len(y) and np.isfinite(y).all(),"window bounds")
    starts=np.arange(len(y)-length+1)
    def integral(a,offset):
        c=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)])
        return np.maximum(c[starts+length-offset]-c[starts],0.)
    def signal(d):
        return np.maximum(np.abs(d)-.005,0.)
    def strength(x):
        return np.sqrt(np.square(x).sum(1)+1.e-12)
    motion=np.zeros_like(starts,dtype=float)
    returns=np.zeros_like(motion)
    for lag in (4,7,11,16,22):
        if 3*lag>=length:
            continue
        d=y[lag:]-y[:-lag]
        u=signal(d)
        motion+=strength(integral(u,lag))/(length-lag)
        turn=np.where(d[lag:]*d[:-lag]<0.,np.minimum(u[lag:],u[:-lag]),0.)
        cycle=np.minimum(turn[lag:],turn[:-lag])
        # A pair of successive direction changes dominates a single reversal.
        back=integral(turn,2*lag)*.2+integral(cycle,3*lag)*1.7
        returns+=strength(back)/(length-2*lag)
    return motion,returns


def preference(motion,returns):
    w=(.08*motion+returns)
    check(w.ndim==1 and len(w)>0 and np.min(w)>=0.,"invalid energy")
    # Avoid unstable decisions on quasi-static segments. Keep the entire
    # support, with a small uniform component to retain realistic entries.
    p=((w+.008)/(w.max()+.008))**4
    return .945*p/p.sum()+.055/len(p)


def offsets(x,mask,rest):
    y=channels(x,mask,rest)
    result=[]
    for length in DURATIONS:
        if length>=len(x):
            result.append((np.ones(1),[0.,0.]))
        else:
            travel,returns=evidence(y,length)
            result.append((preference(travel,returns),[float(travel.max()),float(returns.max())]))
    return result


def source():
    return dict(code=sha256(Path(__file__)),delta=sha256(root()/"short/manifest.json"))


def build():
    rows=old_records()[0]+load_delta()
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    all_rows={}
    for sid,x,m,_,origin,key in rows:
        if origin!="real" or key is None:
            continue
        all_rows[sid]=[dict(p=p.tolist(),scale=s) for p,s in offsets(x,m,rest)]
    dest=root()/"windows.json"
    check(not dest.exists(),"window plan exists")
    write(dest,dict(rows=all_rows,ids=digest([r[0] for r in rows]),digest=digest(all_rows),**source()))
    print("WINDOWS",len(all_rows),sha256(dest))


class Corpus(Old):
    def __init__(self,model,seed):
        super().__init__(model,seed)
        self.original=self.summary
        dev=self.data.device
        forms={v[3][0]:v[5] for v in load_delta()}
        pairs={k:self.lookup[self.bins["real",k][0]] for k in forms.values()}
        extra=load_delta()
        xx=torch.zeros((len(extra),300,60),device=dev)
        self.previous=len(self.rows)
        self.indices={}
        for j,(sid,x,m,_,f,k) in enumerate(extra):
            check(torch.equal(self.mask[self.bins[f,k][0]],torch.as_tensor(m,device=dev)),"changed mask")
            xx[j,:len(x)]=torch.as_tensor(x,device=dev)
            self.indices.setdefault(k,[]).append(len(self.rows))
            self.bins[f,k].append(len(self.rows))
            self.rows.append(sid)
            self.origins.append(f)
        self.data=torch.cat([self.data,(xx-self.mu)/self.std.clamp_min(.001)])
        self.mask=torch.cat([self.mask,torch.as_tensor(np.stack([r[2] for r in extra]),device=dev)])
        self.length=torch.cat([self.length,torch.as_tensor([len(r[1]) for r in extra],device=dev)])
        self.lookup=torch.cat([self.lookup,torch.stack([pairs[r[-1]] for r in extra])])
        plan=load_json(root()/"windows.json")
        check(plan["digest"]==digest(plan["rows"]) and plan["ids"]==digest(self.rows)
              and all(plan[k]==v for k,v in source().items()),"invalid windows")
        self.probs={i:[np.asarray(a["p"]) for a in plan["rows"][sid]] for i,sid in enumerate(self.rows)
                    if sid in plan["rows"]}
        self.summary=dict(old=self.original,counts=dict(Counter(self.origins)),plan=sha256(root()/"windows.json"),
                          ids=plan["ids"],**source())
        self.lens=self.length.cpu().numpy()

    def select(self):
        take=super().select()
        for j,k in enumerate(self.keys):
            # Keep at least two established real examples and any replay slot.
            if k in self.indices and self.rand.random()<.65:
                extra=self.rand.choice(self.indices[k])
                if extra not in take[j*4:j*4+4]:
                    take[j*4]=int(extra)
        return take

    def batch(self,gen):
        pick=self.select()
        dev=self.data.device
        idx=torch.as_tensor(pick,device=dev)
        m=self.mask[idx]
        p=self.lookup[idx,torch.randint(0,2,idx.shape,generator=gen,device=dev)]
        time=torch.arange(180,device=dev)[None]
        scale=self.rand.choice(len(DURATIONS),len(pick),p=[.35,.22,.05,.06,.04,.28])
        starts=[]
        for j,s in zip(pick,scale):
            count=max(1,self.lens[j]-DURATIONS[s]+1)
            starts.append(self.rand.choice(count,p=self.probs[j][s] if j in self.probs else None))
        start=torch.as_tensor(starts,device=dev)
        length=torch.minimum(self.length[idx],torch.as_tensor(np.asarray(DURATIONS)[scale],device=dev))
        live=time<length[:,None]
        use=m[:,None].repeat_interleave(6,-1).bool() & self.live & live[...,None]
        clean=torch.where(use,self.data[idx[:,None],(time+start[:,None]).clamp_max(299)],0.)
        noise=torch.randn(clean.shape,generator=gen,device=dev)
        levels=torch.rand(idx.shape,generator=gen,device=dev)
        levels=torch.where(levels<.06,0.,levels)
        state=torch.lerp(noise,clean,levels[:,None,None])
        self.last=(list(map(int,scale)),list(map(int,starts)))
        return (state,noise,clean,levels,self.text[p],self.lexical[p],m,live,use),pick


if __name__=="__main__":
    build()
