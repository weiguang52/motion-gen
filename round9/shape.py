"""Terminal display-surface protection in the chest frame, independent of the sentence.

All transforms are SO(3) corrections of human shoulder, elbow and wrist rotations.
No finger articulation, root edits, environment solver or iteration over proposals.
"""
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from round1.codec import check,sha256
from round3.intent import EXPRESS
from round4.geometry import matrices
from round6.plane import SOURCE,expmap,rot
from round6.contact import context_mean,ease
from round8.fingers import Fingers,geometry,apply


def identity():
    return sha256(Path(__file__))


def head_model():
    root=Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    def load(k,n,dt=np.float32):
        p=root/(k+".bin")
        check(sha256(p)==SOURCE[k],"wrong display rig")
        return np.fromfile(p,dt).reshape(-1,n)
    v,j=load("v_template",3),load("j_template",3)
    i,w=load("skinIndice",4,np.uint16),load("skinWeights",4)
    used=i[np.arange(len(w)),w.argmax(1)]==15
    i,w,v=i[used],w[used],v[used]
    check(len(v)==1825 and set(i[w>0])=={9,12,15},"head topology")
    # Columns compute exact projected linear blend skinning, relative to joint 9.
    model=[]
    for k in (9,12,15):
        a=(w*(i==k)).sum(1,keepdims=True)
        model.extend([(v-j[k])*a,a])
    center=.5*(v.min(0)+v.max(0))-j[15]
    return j[:22]-j[9],center,np.concatenate(model,axis=1).T


def dot(u,v):
    return (u*v).sum(-1,keepdim=True)


def norm(v):
    return v.square().sum(-1,keepdim=True).clamp_min(1.e-12).sqrt()


def unit(v):
    return v/norm(v)


def cross(u,v):
    return torch.cross(u.expand_as(v),v,dim=-1)


def smooth(v,width=3,sigma=1.35):
    return context_mean(v.flatten(2),width,sigma).reshape_as(v)


def shift(q,direction,amount,rest):
    """Damped gradient of a wrist support plane, at fixed collar and palm normal."""
    upper=q[...,16:18,:,:]
    lower=q[...,18:20,:,:]
    arm=q[...,13:15,:,:]@upper
    fore=arm@lower
    b=apply(fore,rest[20:22]-rest[18:20])
    a=apply(arm,rest[18:20]-rest[16:18])+b
    j=cross(a,direction)
    k=cross(b,direction)
    step=amount/(.72*dot(j,j)+dot(k,k)+.0007)
    axis=torch.stack((.72*step*j,step*k),-3)
    axis=axis*torch.rsqrt(1.+axis.square().sum(-1,keepdim=True)/.32**2)
    dr=expmap(axis)
    new=dr[...,0,:,:,:]@arm
    el=arm.transpose(-1,-2)@dr[...,1,:,:,:]@fore
    up=q[...,13:15,:,:].transpose(-1,-2)@new
    return up,el,new@el


class Correction(Fingers):
    def __init__(self):
        super().__init__(geometry())
        rest,center,skull=head_model()
        for k,v in (("rig",rest),("center",center),("skull",skull),("sign",[[1.],[-1.]])):
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32),persistent=False)

    def arms(self,q):
        a=q[...,13:15,:,:]
        b=a@q[...,16:18,:,:]
        c=b@q[...,18:20,:,:]
        r=self.rig
        w=(r[13:15]+apply(a,r[16:18]-r[13:15])+apply(b,self.upper)+apply(c,self.lower))
        return w,c@q[...,20:22,:,:]

    def support(self,frame,n):
        # Minimum projection and a differentiable point-of-support proxy.
        local=apply(frame.transpose(-1,-2),n)
        x=local.transpose(1,2)@self.cloud
        extent=x.amin(-1).transpose(1,2)[...,None]
        arm=((-x/.004).softmax(-1)@self.cloud.transpose(-1,-2)).transpose(1,2)
        return extent,apply(frame,arm)

    def move(self,q,n,d,goal):
        a,b,f=shift(q,n,d,self.rig)
        hand=f.transpose(-1,-2)@goal
        new=matrices(torch.cat([a,b,hand],-3)[...,:2].flatten(-2))
        return torch.cat([q[...,:16,:,:],new],-3)

    def bilateral(self,q,blend):
        w,h=self.arms(q)
        up=h[...,1]*self.sign
        mean=unit(up.mean(-2,keepdim=True))
        facing=dot(up[...,:1,:],up[...,1:,:])
        diff=w[...,:1,:]-w[...,1:,:]
        sep=dot(diff,mean)
        radial=norm(diff-sep*mean)
        # Opposing surfaces only. Keep open arms, crossed forearms and
        # separated hands out of the near-contact neighbourhood.
        proximity=ease((.285-norm(diff))/.125)*ease((.165-radial)/.09)
        aligned=ease((facing+.18)/.60)*ease((mean[...,:1]+.04)/.73)
        local=blend*aligned*proximity
        a=cross(up,mean.expand_as(up))
        factor=ease((.225-sep.abs())/.11)
        step=smooth(a*local*factor*1.03)
        hand=expmap(step)@h
        axes=mean*self.sign
        extent,_=self.support(hand,axes)
        boundary=.0045-extent.sum(-2,keepdim=True)
        # Translate the entire approach in a neighbourhood by its needed
        # clearance. Per-frame clipping alone erases repeated open/close motion.
        signed=(boundary-sep).clamp(0.,.21)
        needed=local*signed
        pool=F.max_pool1d(needed.flatten(2).transpose(1,2),29,1,14).transpose(1,2)
        peak=smooth(pool.reshape_as(needed),5,2.3)
        d=torch.maximum(needed,local*peak)
        d=d+.45*local*ease(peak/.044)*(peak+sep-boundary).clamp(0.,.139)
        d=.5*torch.maximum(.92*d,smooth(d,2,.82))
        q=self.move(q,axes,d.expand_as(extent),hand)
        w,h=self.arms(q)
        gap=dot(w[...,:1,:]-w[...,1:,:],mean)
        extra=(boundary-gap).clamp(0.,.06)*local
        return self.move(q,axes,(.54*extra).expand_as(extent),h)

    def head_planes(self,q):
        neck=q[...,12,:,:]
        skull=neck@q[...,15,:,:]
        base=self.rig[12].expand_as(neck[...,0])
        head=base+apply(neck,self.rig[15]-self.rig[12])
        center=head+apply(skull,self.center)
        return base,neck,head,skull,center[...,None,:]

    def plane(self,meta,n):
        base,neck,head,skull,_=meta
        z=torch.zeros_like(n[...,:1])
        x=torch.cat((n,z,n@neck,dot(n,base[...,None,:]),n@skull,dot(n,head[...,None,:])),-1)
        return (x@self.skull).amax(-1,keepdim=True)

    def cranial(self,q,blend):
        meta=self.head_planes(q)
        c=meta[-1]
        w,h=self.arms(q)
        arm=w-c
        ray=h[...,0]*self.sign
        # When distal fingers point into the skull, sliding tangentially lets
        # proximal anatomy remain near the face without the fingers going through.
        toward=dot(unit(arm),-ray)
        distal=norm(arm+.147*ray)
        near=ease((.342-norm(arm))/.060)*ease((.246-distal)/.060)*ease((toward-.38)/.32)
        near=near*blend
        pull=-near*(norm(arm)-.204).clamp(0.,.088)
        q=self.move(q,unit(arm),smooth(pull),h)
        w,h=self.arms(q)
        surf=unit(w-c)
        tangent=unit(ray-dot(ray,surf)*surf)
        tilt=.67*ease((-dot(ray,surf)-.30)/.60)
        n=unit(surf+smooth(tilt*tangent,2,1.))
        wall=self.plane(meta,n)
        for i in range(3):
            w,h=self.arms(q)
            extent,point=self.support(h,n)
            delta=(wall+.005-dot(w,n)-extent).clamp(0.,.14)*blend
            # A distant hand may be on the far side of this candidate
            # plane; the contact is only meaningful near the skull.
            delta=delta*ease((.36-norm(w-c))/.055)
            moment=cross(point,n)
            gain=dot(moment,moment)
            turn=delta*moment/(gain+.00055)
            turn=turn*torch.rsqrt(1.+dot(turn,turn)/.37**2)
            turn=smooth(turn,4,1.67)
            new=expmap(turn)@h
            if i<2:
                lower=q[...,13:15,:,:]@q[...,16:18,:,:]@q[...,18:20,:,:]
                q=torch.cat((q[...,:20,:,:],lower.transpose(-1,-2)@new),-3)
                continue
            extra=(wall+.005-dot(w,n)-self.support(new,n)[0]).clamp(0.,.10)*blend
            extra=extra*ease((.36-norm(w-c))/.055)
            push=torch.maximum(extra,smooth(extra,2,.89))
            q=self.move(q,n,push,new)
        return q

    def share_twist(self,before,q):
        """Spread axial rotation along a forearm without moving the wrist or fingers."""
        hand=q[...,20:22,:,:]
        change=hand@before[...,20:22,:,:].transpose(-1,-2)
        axis=unit(self.lower).expand_as(hand[...,0])
        # Exact least-change twist from the two rotation frames around the
        # forearm bone. Work without angle unwrapping for small corrections.
        x,y,z=change.unbind(-2)
        vee=torch.stack([z[...,1]-y[...,2],x[...,2]-z[...,0],y[...,0]-x[...,1]],-1)
        trace=x[...,0]+y[...,1]+z[...,2]
        amount=dot(axis,vee)/(.15+(trace[...,None]-dot(axis,apply(change,axis))).clamp_min(.6))
        turn=expmap(axis*.36*torch.tanh(smooth(amount)*1.57))
        return torch.cat((q[...,:18,:,:],q[...,18:20,:,:]@turn,turn.transpose(-1,-2)@hand),-3)

    def adjust(self,x,n,kind):
        t=torch.arange(x.shape[1],device=x.device)[None]
        edge=t.minimum(n[:,None]-1)
        clean=x.gather(1,edge[...,None].expand_as(x))
        active=(kind==EXPRESS)[:,None]
        gain=(active*ease((t+1.)/6.))[:,:,None,None]
        before=rot(clean)
        q=self.bilateral(before,gain)
        q=self.share_twist(before,self.cranial(q,gain))
        # Exact fall-through on untouched frames. Finger-floor protection
        # downstream recomputes all relative coordinates in the original rig.
        delta=(q[...,16:22,:,:]-before[...,16:22,:,:]).abs().amax((-3,-2,-1))
        change=active & (delta>4.e-5) & (t<n[:,None])
        body=torch.where(change[...,None],q[...,16:22,:,:2].flatten(-3),x[...,99:135])
        return torch.cat((x[...,:99],body,x[...,135:]),-1)

    def project(self,seq,prev,n,kind,plane):
        return super().project(self.adjust(seq,n,kind),prev,n,kind,plane)
