"""One common velocity for prefix sampling, offline and captured. No motion clock."""
from typing import NamedTuple
import re

import numpy as np
import torch

from round1.codec import check, read_npz
from round3.intent import EXPRESS, CHANGE, QUIET, GENERIC
from round4.control import Lite, velocity_target
from round4.geometry import relative
from round4.sample import state_and_route
from round5.sample import prepare
from round5.text import plan_text, word_features
from round6.reach import horizontal_constraint
from round6.palm import window
from round6.text import _UP_ONLY, _STILL_ONLY, STAND, STILL
from round6.train import weights as contact_weights
from .learn import weights
from .sole import Sole, template
from .calibrate import Evidence


class Instruction(NamedTuple):
    state: int
    kind: int
    text: str


def parse(text, joints):
    state = state_and_route(text, joints)[0]
    kind, motion, _ = plan_text(text, state == 2)
    clean = " ".join(text.strip().rstrip(".!?").replace("’","'").split())
    if state == 2:
        if _STILL_ONLY.fullmatch(clean):
            kind, motion = QUIET, STILL
        elif _UP_ONLY.fullmatch(clean):
            kind = CHANGE
            motion = text.strip() if re.search(r"\b(floor|ground)\b",clean,re.I) else STAND
    if state == 1 and kind == GENERIC:
        kind = EXPRESS
    return Instruction(state,kind,motion)


class Field(Lite):
    def __init__(self, model, support, seed):
        super().__init__(model)
        params = read_npz(support)
        # Load the shared support / LoRA trunk only, never instantiate the R5 oscillator.
        transfer = {k:torch.from_numpy(v) for k,v in params.items() if not k.startswith("articulation.")}
        self.load_state_dict(transfer,strict=True)
        self.flow, self.record = weights(seed)
        self.head, self.contact = contact_weights(seed)
        self.sole = Sole(template())
        self.evidence = Evidence(self.record)

    def conditions(self, clean, valid, plans, sentence, strength=1.):
        states = torch.tensor([p.state for p in plans],device=clean.device)
        kinds = torch.tensor([p.kind for p in plans],device=clean.device)
        cache, ctx = prepare(self, clean, valid, 20, states,kinds)
        words = np.stack([word_features(p.text) for p in plans])
        lang, parts, trust = self.evidence(self.flow,sentence,torch.as_tensor(words,device=clean.device))
        supported = ((states==2)|(states==1)) & (kinds==EXPRESS)
        confidence = (trust*parts*strength).repeat_interleave(6,-1)*supported[:,None]
        stance = (states==1)&supported
        n = valid[:,20:].sum(1)
        return (*cache, lang, parts, confidence, stance, n), ctx

    def velocity(self, raw, x, t, aux, mu, std, keep, rest):
        ref, blend, _, release, express, quiet, lang, parts, conf, standing, n = aux
        ticks = torch.arange(180,device=raw.device)[None]
        motion = x[:,:180,75:135]
        local = self.flow(motion,t,lang,parts,ticks<n[:,None])
        native = raw[:,:180,75:135]
        a = torch.lerp(native,local,.97*conf[:,None])
        top = torch.cat((raw[:,:180,:75],a,raw[:,:180,135:]),-1)
        v = torch.cat((top,raw[:,180:]),1)
        dt = 1.-t[:,None,None]
        physical = torch.where(keep, x+dt*v, 0.)*std+mu
        y = (self.height(physical)-mu[1])/std[1]
        vy = velocity_target(y[...,None],x[...,1:2],t)
        amount = release[...,None]*(.68*t[:,None,None])
        v = torch.cat([v[...,:1],v[...,1:2]+amount*(vy-v[...,1:2]),v[...,2:]],-1)
        # Preserve the actual last stance on upper-body instructions. Release for rises.
        floor = (express | quiet)[...,None] & (self.part==0)
        gain = torch.where(floor,blend*(dt*3.5).clamp_max(1.),blend)
        gain = torch.where(standing[:,None,None] & (self.part==0),1.,gain)
        # A confident local observation can leave other limbs near their
        # support pose. No such restraint on novel text or on a transition.
        missing = (conf.amax(-1,keepdim=True)-conf).clamp_min(0.)[:,None]
        free = gain[...,75:135]
        free = free+(1.-free)*.32*missing
        gain = torch.cat((gain[...,:75],free,gain[...,135:]),-1)
        v = v+gain*(velocity_target(ref,x,t)-v)
        rel = relative(torch.where(keep,x+dt*v,0.)*std+mu,rest)
        z = torch.where(keep[135:],(rel-mu[135:])/std[135:],0.)
        target = velocity_target(z,x[...,135:],t)
        weight = .9*(express | standing[:,None])[...,None]
        return torch.cat((v[...,:135], v[...,135:]+weight*(target-v[...,135:])), -1)

    def terminal(self, x, v, aux, mu, std, keep):
        ref, _, _, release, express, quiet, _, _, _, standing, n = aux
        ix = torch.arange(180,device=x.device)[None]
        edge = ix.minimum(n[:,None]-1)
        sigma = torch.where(keep,std,0.)
        base = x[:,:180]+v[:,:180]/16.
        prev = ref*sigma+mu
        y = base.gather(1,edge[...,None].expand_as(base))*sigma+mu
        kind = release[:,0].long()*CHANGE + (express[:,0]|standing).long()*EXPRESS
        kind = kind + quiet[:,0].long()*QUIET
        out = self.head(torch.cat([prev,y],1),kind)
        out = horizontal_constraint(y,out,kind,self.head.plane.rest)
        out = window(out,prev,kind,self.head.plane,n)
        out = self.sole.project(out,n)
        endpoint = torch.where(keep,(out-mu)/std,0.)
        where = (ix<n[:,None]) & (kind[:,None]!=GENERIC)
        change = torch.where(where[...,None],(endpoint-base)*16.,0.)
        return torch.cat([v[:,:180]+change,v[:,180:]],1)
