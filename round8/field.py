"""R8 single-stream local conditioning and terminal contact controls."""
from pathlib import Path
import torch
import numpy as np
from torch import nn

from round1.codec import check,sha256
from round3.protocol import load_json
from round3.intent import GENERIC,EXPRESS,CHANGE,QUIET
from round6.palm import window
from round6.reach import horizontal_constraint
from round7.natural import embedding
from round7.field import Field as Prior
from .balance import retain_heading,support
from .data import root
from .fingers import Fingers,geometry
from round5.sample import prepare
from round5.text import word_features
from .data import parent,TEXT,TEACHER
from .boundary import alignment
from .lexical import Lexicon
from . import bank


class Evidence(nn.Module):
    """Soft retrieval of *text and observed parts only*. No motion exemplars at inference."""
    def __init__(self):
        super().__init__()
        record=load_json(root()/"calibration.json")
        file=root()/"calibration.npz"
        check(record["source"]==sha256(Path(bank.__file__)) and record["sha256"]==sha256(file)
             and record["scores"]==sha256(root()/"agreement.json")
             and record["delta"]==sha256(root()/"delta/manifest.json"),"wrong evidence")
        self.identity=record["sha256"]
        meta=parent()/"teacher/manifest.json"
        check(sha256(meta)==TEACHER,"unexpected calibration vocabulary")
        self.lexicon=Lexicon(load_json(meta)["captions"]+TEXT)
        with np.load(file,allow_pickle=False) as values:
            count=values["count"]
            self.register_buffer("observed",torch.tensor(count>1.))
            q=values["quality"]
            self.register_buffer("prior",torch.tensor(np.log(count+.14+.30*np.minimum(q,1.))))
            self.register_buffer("available",torch.tensor(values["parts"]))

    def forward(self,flow,sentence,lexical,coverage):
        z=embedding(sentence,lexical)
        sim=z@flow.keys.T
        logits=sim*68.+self.prior
        native=logits.softmax(-1)
        mass=(native*self.observed).sum(-1,keepdim=True)
        bonus=(coverage*23.+sim*51.+self.prior).masked_fill(~self.observed,-1.e4)
        # Evidence from several measured observations can beat a noisy
        # singleton. The boost vanishes with low probability or poor coverage.
        repeated=bonus.softmax(-1)
        odds=1.+12.*mass*(coverage*repeated).sum(-1,keepdim=True)
        weights=repeated*(mass*odds)+native*(~self.observed)
        weights=weights/weights.sum(-1,keepdim=True)
        confidence=((sim*weights).sum(-1,keepdim=True)-.65).mul(36.).sigmoid()
        parts=(weights@self.available+.02*(weights@flow.parts))/1.02
        ctx=flow.language(10.*(.12*z+.88*(weights@flow.keys)))
        return ctx,parts,confidence


def weights(seed,device="cuda",stage=None):
    from .learn import weights as origin
    from .motion import weights as updated
    from .episode import weights as latest
    mode=stage or "episode"
    if mode=="sustain":
        from .sustain import weights as sustained
        return sustained(seed,device)
    if mode=="episode":
        return latest(seed,device)
    check(mode in ("calibrated","motion"),"unknown weights")
    return (updated if mode=="motion" else origin)(seed,device)


class Field(Prior):
    def __init__(self,model,path,seed,stage=None):
        super().__init__(model,path,seed)
        self.flow,self.record=weights(seed,stage=stage)
        self.evidence=Evidence()
        self.fingers=Fingers(geometry())

    def conditions(self,clean,valid,plans,sentence,strength=1.):
        dev=clean.device
        states=torch.tensor([p.state for p in plans],device=dev)
        kinds=torch.tensor([p.kind for p in plans],device=dev)
        cache,ctx=prepare(self,clean,valid,20,states,kinds)
        words=torch.as_tensor(np.stack([word_features(p.text) for p in plans]),device=dev)
        lex=torch.as_tensor(np.stack([self.evidence.lexicon(p.text) for p in plans]),device=dev)
        lang,parts,trust=self.evidence(self.flow,sentence,words,lex)
        supported=((states==2)|(states==1)) & (kinds==EXPRESS)
        conf=(trust*parts*strength).repeat_interleave(6,-1)*supported[:,None]
        aux=(*cache,lang,parts,conf,(states==1)&supported,valid[:,20:].sum(1))
        heading=torch.tensor([retain_heading(q) for q in plans],device=valid.device)
        return (*aux,heading),ctx

    def velocity(self,raw,x,t,aux,mu,std,keep,rest):
        return super().velocity(raw,x,t,aux[:-1],mu,std,keep,rest)

    def terminal(self,x,v,aux,mu,std,keep):
        ref,_,_,release,express,quiet,_,_,conf,standing,n,heading=aux
        ix=torch.arange(180,device=x.device)[None]
        edge=ix.minimum(n[:,None]-1)
        sigma=torch.where(keep,std,0.)
        base=x[:,:180]+v[:,:180]/16.
        prev=ref*sigma+mu
        y=base.gather(1,edge[...,None].expand_as(base))*sigma+mu
        y=alignment(y,prev,n,conf,mu)
        kind=release[:,0].long()*CHANGE+(express[:,0]|standing).long()*EXPRESS
        kind=kind+quiet[:,0].long()*QUIET
        plane=self.head.plane
        out=self.head(torch.cat([prev,y],1),kind)
        out=horizontal_constraint(y,out,kind,plane.rest)
        out=window(out,prev,kind,plane,n)
        out=support(out,prev,n,heading&release[:,0],standing,plane.rest)
        out=self.sole.project(out,n)
        out=self.fingers.project(out,prev,n,kind,plane)
        endpoint=torch.where(keep,(out-mu)/std,0.)
        where=(ix<n[:,None]) & (kind[:,None]!=GENERIC)
        change=torch.where(where[...,None],(endpoint-base)*16.,0.)
        return torch.cat([v[:,:180]+change,v[:,180:]],1)
