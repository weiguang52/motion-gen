"""Contact correction on the predicted future only. No robot or articulated-finger IK."""
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn

from round1.codec import check,sha256
from round3.intent import QUIET
from round4.geometry import relative,matrices
from round6.plane import SOURCE,rot,expmap
from round6.contact import context_mean,ease


def geometry():
    base=Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    def load(k,n,dt=np.float32):
        f=base/(k+".bin")
        check(sha256(f)==SOURCE[k],"unexpected mesh")
        return np.fromfile(f,dt).reshape(-1,n)
    v=load("v_template",3)
    rest=load("j_template",3)
    indices=load("skinIndice",4,np.uint16)
    weights=load("skinWeights",4)
    owned=indices[np.arange(len(v)),weights.argmax(1)]
    hands=[]
    for s in range(2):
        chain=[20+s,*range(22+s*15,37+s*15)]
        mask=np.isin(owned,chain)
        # With default finger pose every nonzero skin transform must be the
        # same rigid wrist transform, including the thumb and little finger.
        check(mask.sum()==2299 and np.isin(indices[mask][weights[mask]>0],chain).all()
             and np.abs(weights[mask].sum(1)-1).max()<2.e-6,"incompatible hand topology")
        hands.append((v[mask]-rest[20+s]).T)
    return np.stack(hands),rest[18:20]-rest[16:18],rest[20:22]-rest[18:20]


def apply(q,v):
    return (q@v[...,None]).squeeze(-1)


class Fingers(nn.Module):
    def __init__(self,assets):
        super().__init__()
        for k,v in zip(("cloud","upper","lower"),assets):
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32),persistent=False)

    def measure(self,q,y,plane):
        pts,axes,_=plane.arms(q,y)
        wrist=pts[...,3,1]
        up=axes[...,3,:]
        dots=up.transpose(1,2)@self.cloud
        low=dots.amin(-1).transpose(1,2)+wrist
        weights=(-dots/.004).softmax(-1)
        arm=(weights@self.cloud.transpose(-1,-2)).transpose(1,2)
        return low,axes,arm

    def step(self,q,axes,point,required):
        # Damped minimum-change update for two 3-DOF arm chains. Use the
        # derivative of an active surface point, not the wrist centre.
        elbow=q[...,18:20,:,:]
        hand=q[...,20:22,:,:]
        v=self.lower+apply(hand,point)
        u=self.upper+apply(elbow,v)
        levers=torch.stack((u,v,point),-2)
        j=torch.cross(levers,axes[...,1:,:],dim=-1)
        weighted=torch.cat((j[...,:1,:]*.57,j[...,1:2,:],j[...,2:,:]*1.6),-2)
        amt=required/((j*weighted).sum((-2,-1))+.00048)
        dr=weighted*amt[...,None,None]
        du=dr*(1.+(dr**2).sum(-1,keepdim=True)/.21**2).rsqrt()
        sm=context_mean(du.flatten(-3),4,1.75).unflatten(-1,(2,3,3))
        update=expmap(sm.transpose(-3,-2).flatten(-3,-2))
        return torch.cat((q[...,:16,:,:],q[...,16:22,:,:]@update),-3)

    def project(self,seq,prev,n,kind,plane):
        t=torch.arange(seq.shape[1],device=seq.device)[None]
        x=seq.gather(1,t.minimum((n-1)[:,None])[...,None].expand_as(seq))
        q=rot(x)
        low,axes,tip=self.measure(q,x[...,1],plane)
        quiet=(kind==QUIET)[:,None]
        # A historic hand can already intersect the template ground. Blend in
        # on future frames and cap quiet angular displacement from that pose.
        phase=.17+.83*ease((t+1.)/torch.where(quiet,6.,4.))
        target=low+(.004-low).clamp_min(0.)*phase[...,None]
        q=self.step(q,axes,tip,(target-low).clamp_min(0.))
        low,axes,tip=self.measure(q,x[...,1],plane)
        q=self.step(q,axes,tip,(target-low).clamp_min(0.))
        start=rot(prev)[...,16:22,:,:]
        active=q[...,16:22,:,:]
        distance=((active-start).square().sum((-2,-1))*.125+1.e-8).sqrt()
        factor=(.176/distance).clamp_max(1.)[...,None,None]
        bounded=matrices((start+factor*(active-start))[...,:2].flatten(-2))
        chosen=torch.where(quiet[...,None,None,None],bounded,active)
        body=torch.cat((x[...,:99],chosen[...,:2].flatten(-3)),-1)
        out=torch.cat((body,relative(body,plane.rest)),-1)
        return torch.where((t<n[:,None])[...,None],out,seq)
