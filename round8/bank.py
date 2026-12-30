"""Source-balanced minibatches for a warm start from R7, with soft teacher replacement."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from round1.codec import check,sha256
from round3.protocol import PACK,write
from round5.clean import digest
from round5.text import word_features
from round7.natural import embedding
from .data import records,root,SOURCE,TEACHER
from .quality import load


def distribution(terms):
    w=np.asarray(terms,float)
    check(len(w)>0 and np.isfinite(w).all() and ((w>=0)&(w<=1)).all(),"invalid scores")
    # Never renormalize a whole population of mismatched teachers to full mass.
    confidence=min(1.,float(w.mean())*1.4)
    p=(.0001+w*w)
    return confidence,p/p.sum()


def build():
    rows, phrases, _, _=records()
    scores=load()
    lookup={s:i for i,s in enumerate(phrases)}
    n=len(phrases)
    measured=np.zeros(n,np.float32)
    k=np.zeros(n,np.float32)
    parts=np.zeros((n,10),np.float32)
    for sid,_,mask,forms,origin,_ in rows:
        for form in forms:
            i=lookup[form]
            if origin=="real":
                measured[i]+=1./len(forms)
                parts[i]+=mask/len(forms)
            else:
                k[i]+=scores[sid]["quality"]/len(forms)
    check(abs(measured.sum()-507)<1.e-4 and n==350,"unsupported revision")
    path=root()/"calibration.npz"
    with path.open("xb") as f:
        np.savez(f,count=measured,parts=parts/np.maximum(measured[:,None],1.),quality=k)
    write(root()/"calibration.json",dict(sha256=sha256(path),source=sha256(Path(__file__)),
          delta=sha256(root()/"delta/manifest.json"),scores=sha256(root()/"agreement.json")))
    print("EVIDENCE",len(phrases),float(measured.sum()),sha256(path))


class Corpus:
    def __init__(self, model,seed):
        rows, phrases, lang, meta=records()
        scores=load()
        self.rows=[r[0] for r in rows]
        self.origins=[r[4] for r in rows]
        self.bins={}
        for i,r in enumerate(rows):
            self.bins.setdefault((r[4],r[5]),[]).append(i)
        self.keys=sorted(k for f,k in self.bins if f=="real" and k is not None)
        self.n=4*len(self.keys)
        self.b=self.n+8
        self.rand=np.random.default_rng(seed+1013)
        self.sampling={}
        for (family,k),ids in self.bins.items():
            if family!="real":
                self.sampling[k]=distribution([scores[self.rows[j]]["quality"] for j in ids])
        self.summary=dict(counts=dict(Counter(self.origins)),classes=self.keys,
            ids=digest(self.rows),teacher=TEACHER,source=SOURCE,normalization=meta["stats"],
            delta=sha256(root()/"delta/manifest.json"),agreement=sha256(root()/"agreement.json"),
            probability={k:self.sampling[k][0] if k in self.sampling else 0. for k in self.keys})
        device=model.keys.device
        self.text=torch.tensor(lang,dtype=torch.float32,device=device)
        self.lexical=torch.as_tensor(np.stack([word_features(s) for s in phrases]),device=device)
        self.mask=torch.tensor(np.stack([r[2] for r in rows]),device=device)
        self.length=torch.tensor([len(r[1]) for r in rows],device=device)
        index={s:i for i,s in enumerate(phrases)}
        self.lookup=torch.tensor([[index[s] for s in r[3]] for r in rows],device=device)
        model.keys.copy_(embedding(self.text,self.lexical))
        model.parts.zero_().index_add_(0,self.lookup.flatten(),self.mask.repeat_interleave(2,0))
        model.parts.div_(torch.bincount(self.lookup.flatten(),minlength=len(index))[:,None])
        stats=[Path("stats")/k for k in ("Mean.npy","Std.npy")]
        check([sha256(f) for f in stats]==meta["stats"],"changed statistics")
        self.mu,self.std=[torch.tensor(np.load(f,allow_pickle=False).reshape(-1)[75:135],
                        dtype=torch.float32,device=device) for f in stats]
        self.rest=torch.as_tensor(np.load(PACK/"rest.npy",allow_pickle=False),device=device,dtype=torch.float32)
        self.live=self.std>=.001
        x=np.zeros((len(rows),300,60),np.float32)
        for i,r in enumerate(rows):
            x[i,:len(r[1])]=r[1]
        self.data=(torch.tensor(x,device=device)-self.mu)/self.std.clamp_min(.001)

    def select(self):
        take=[]
        for k in self.keys:
            real=self.rand.choice(self.bins["real",k],4,replace=False)
            if k in self.sampling:
                credit,probs=self.sampling[k]
                if self.rand.random()<credit:
                    real[-1]=self.rand.choice(self.bins["paired",k],p=probs)
            take.extend(real)
        take.extend(self.rand.choice(self.bins["real",None],2,replace=False))
        take.extend(self.rand.choice(self.bins["diverse",None],6,replace=False,p=self.sampling[None][1]))
        return list(map(int,take))

    def batch(self,gen):
        pick=self.select()
        dev=self.data.device
        idx=torch.tensor(pick,device=dev)
        m=self.mask[idx]
        p=self.lookup[idx,torch.randint(0,2,idx.shape,generator=gen,device=dev)]
        time=torch.arange(180,device=dev)[None]
        use_window=torch.randint(75,181,idx.shape,generator=gen,device=dev)
        use_window=torch.where(torch.rand(idx.shape,generator=gen,device=dev)<.55,180,use_window)
        length=torch.minimum(self.length[idx],use_window)
        # Random offsets, no repetition, no extrema selection or time warping.
        start=(torch.rand(idx.shape,generator=gen,device=dev)*(self.length[idx]-length+1)).floor().long()
        live=time<length[:,None]
        use=m[:,None].repeat_interleave(6,-1).bool() & self.live & live[...,None]
        clean=torch.where(use,self.data[idx[:,None],(time+start[:,None]).clamp_max(299)],0.)
        noise=torch.randn(clean.shape,generator=gen,device=dev)
        levels=torch.rand(idx.shape,generator=gen,device=dev)
        levels=torch.where(levels<.06,0.,levels)
        state=torch.lerp(noise,clean,levels[:,None,None])
        return (state,noise,clean,levels,self.text[p],self.lexical[p],m,live,use),pick


if __name__=="__main__":
    build()
