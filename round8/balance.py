"""Resolve unintended yaw and allow bounded, movement-driven standing sway.

All changes take place on predicted future rotations in the last flow step.
No future ground truth, hard-coded phase, or externally generated root path.
"""
import re
import torch
from round4.geometry import relative
from round6.contact import context_mean,ease
from round6.plane import expmap,rot


def retain_heading(plan):
    from round3.intent import CHANGE
    # Never overrule an explicit change of heading.
    positive=re.sub(r"\b(?:without|avoid|avoids|not|never)\s+(?:turn|rotat|pivot|spin)\w*",
                    "",plan.text.lower())
    return plan.state==2 and plan.kind==CHANGE and not bool(
        re.search(r"\b(?:turn\w*|rotat\w*|pivot\w*|spin\w*|twist\w*|fac(?:e|es|ing) (?:to |a |the )?(?:new|different|left|right|back|another|opposite)|"
                  r"about-face|clockwise|counterclockwise)\b",positive))


def azimuth(r):
    # Blend toward the projected right axis when the forward vector is vertical.
    a,b=r[...,0,2],r[...,2,2]
    w=ease((.48-torch.sqrt(a*a+b*b+1.e-8))/.35)
    return torch.atan2(a*(1.-w)-w*r[...,2,0],b*(1.-w)+w*r[...,0,0])


def turn(a):
    c,s=a.cos(),a.sin()
    return torch.stack((c,s,-s,c),-1).unflatten(-1,(2,2))


def xz(v):
    return torch.stack((v[...,0],v[...,2]),-1)


def mv(r,v):
    return (r@v[...,None]).squeeze(-1)


def adjust_heading(q,xyz,position,n):
    # q, xyz and position include one reference sample at index zero.
    angle=azimuth(q[:,:,0])
    d=angle[:,1:]-angle[:,:-1]
    path=torch.atan2(d.sin(),d.cos()).cumsum(1)
    idx=torch.arange(path.shape[1],device=q.device)[None]
    end=(n-1).unsqueeze(1)
    safe=path.gather(1,idx.minimum(end))
    trend=context_mean(safe[...,None],8,3.15).squeeze(-1)
    # Robust quadratic heading penalty with slack for normal weight transfer.
    target=trend-.17*torch.tanh(trend/.42)
    delta=-target*ease((idx+1.)/10.)
    # Cap rate of correction around a near-singular pelvis. No discontinuous wrap.
    raw_step=torch.diff(delta,dim=1,prepend=delta[:,:1]*0.)
    delta=raw_step.clamp(-.14,.14).cumsum(1)
    now=turn(delta)
    before=turn(torch.cat([delta[:,:1]*0.,delta[:,:-1]],1))
    # A pelvis-only rotation would move a planted foot. Integrate the corrected
    # displacement around a contact-weighted pivot instead. Prefer low, slow
    # contacts. Support may change as the hands leave the ground.
    contacts=torch.cat((xyz[:,:,7:9],xyz[:,:,10:12],xyz[:,:,20:22]),2)
    world=contacts+position[:,:,None]
    speed=torch.diff(world,dim=1).square().sum(-1)
    err=.5*(world[:,:-1,:,1]+world[:,1:,:,1]).clamp_min(0.)
    w=(-err/.041-speed/.0012).softmax(-1)
    pivot=(xz(contacts[:,:-1])*w[...,None]).sum(2)
    step=mv(now,torch.diff(xz(position),dim=1))-mv(now-before,pivot)
    root=xz(position[:,:1])+step.cumsum(1)
    z=delta*0
    origin=expmap(torch.stack((z,delta,z),-1))@q[:,1:,0]
    return origin,root


def lean(q,xyz,position,n):
    # Quasi-static response to relative limb movement about a shared ankle
    # support point. Elbows, wrists and head contribute in proportion to mass.
    center=(.025*(xyz[:,:,20]+xyz[:,:,21])+.045*(xyz[:,:,18]+xyz[:,:,19])+
            .08*xyz[:,:,15]+.12*xyz[:,:,9])
    change=xz(center[:,1:]-center[:,:1])
    t=torch.arange(change.shape[1],device=q.device)[None]
    last=(n-1)[:,None]
    safe=change.gather(1,t.minimum(last)[...,None].expand(-1,-1,2))
    sway=-.020*torch.tanh(context_mean(safe,8,3.5)/.023)*ease((t+1)/14.)[...,None]
    hip=position[:,1:]
    pivot=xyz[:,1:,7:9].mean(2)
    theta=sway/(-pivot[...,1:2]).clamp_min(.52)
    a=expmap(torch.stack((theta[...,1],theta[...,0]*0,-theta[...,0]),-1))
    body=q[:,1:,0]
    changed=a@body
    pos=hip+pivot-mv(a,pivot)
    # Cancel the tilt in each ankle frame, preserving foot world orientation.
    pre=body[:,:,None]@q[:,1:,1:3]@q[:,1:,4:6]
    ankle=pre.transpose(-1,-2)@a.transpose(-1,-2)[:,:,None]@pre@q[:,1:,7:9]
    return changed,ankle,pos


def support(seq,prev,n,heading,standing,rest):
    # Input XYZ is already FK-consistent from the contact model.
    t=torch.arange(seq.shape[1],device=seq.device)[None]
    safe=seq.gather(1,t.minimum((n-1)[:,None])[...,None].expand_as(seq))
    x=torch.cat((prev,safe),1)
    q=rot(x)
    xyz=x[...,135:].unflatten(-1,(22,3))
    position=x[...,:3]+rest[0]
    r,p=adjust_heading(q,xyz,position,n)
    stand,foot,hip=lean(q,xyz,position,n)
    up=standing[:,None,None,None]
    active=heading[:,None,None,None]
    root=torch.where(active,r,torch.where(up,stand,q[:,1:,0]))
    ankle=torch.where(up[...,None],foot,q[:,1:,7:9])
    body=torch.cat((root[:,:,None],q[:,1:,1:7],ankle,q[:,1:,9:]),2)
    h=position[:,1:,1]
    raised=torch.stack((p[...,0],h,p[...,1]),-1)
    tr=torch.where(active[...,0],raised,hip)-rest[0]
    y=torch.cat((tr,body[...,:2].flatten(-3)),-1)
    z=torch.cat((y,relative(y,rest)),-1)
    use=(heading|standing)[:,None]&(t<n[:,None])
    return torch.where(use[...,None],z,seq)
