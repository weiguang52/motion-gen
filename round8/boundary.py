"""Local boundary cues, evaluated before the final contact layer."""
import torch
from round4.geometry import matrices
from round6.plane import rot,expmap
from round6.contact import ease
from .balance import azimuth


def alignment(y,prev,n,conf,neutral):
    # When looking sideways, an expressive motion need not first turn
    # back to the canonical world front. Transfer the slow relative neck
    # heading, while leaving the actual generated oscillations free.
    ix=torch.arange(y.shape[1],device=y.device)[None]
    q=rot(y)
    p=rot(prev)
    live=(ix>=12)&(ix<n[:,None])
    posed=q[:,:,12]@q[:,:,15]
    base=p[:,:,12]@p[:,:,15]
    def pitch(r):
        return torch.asin((-r[...,1,2]).clamp(-1.,1.))
    def offset(current,start):
        def center(v):
            return torch.where(live,v,0.).sum(1,keepdim=True)/live.sum(1,keepdim=True).clamp_min(1)
        mean=torch.atan2(center(current.sin()),center(current.cos()))
        a=start-mean
        return torch.atan2(a.sin(),a.cos()),center((current-mean).sin().square())+.002
    yaw,ey=offset(azimuth(posed),azimuth(base))
    tilt,ep=offset(pitch(posed),pitch(base))
    # Preserve starting direction most strongly on relatively quiet axes.
    gain=ease((ix+1.)/14.)*conf[:,:1]
    dy=.84*torch.tanh(yaw/.84)*(ep/(ey+ep)).sqrt()*gain
    dp=.49*torch.tanh(tilt/.49)*(ey/(ey+ep)).sqrt()*gain
    zero=dy*0
    neck=expmap(torch.stack((dp,dy,zero),-1))@q[:,:,12]
    # A raised, uninstructed arm may have been left in the air by the
    # previous gesture. Give it a smooth route towards the learned mean.
    # Only if the hand is clear of any low support and moving unilaterally.
    points=prev[...,135:].unflatten(-1,(22,3))
    height=points[:,:,20:22,1]-points[:,:,16:18,1]
    arm=conf[:,6:18:6]
    relax=(arm.flip(1)-arm).clamp_min(0.)[:,None]*ease((height+.12)/.20)
    gate=relax.expand(-1,y.shape[1],-1)
    old=q[:,:,12:]
    avg=matrices(neutral[75:135].unflatten(-1,(10,6)))
    mix=torch.cat((zero[...,None],gate,zero[...,None],gate.repeat(1,1,3)),2)
    # Interpolate from the *observed* orientation. Steering from the
    # moving prediction itself can give the passive arm a second gesture.
    phase=ease((ix+1.)/21.)[...,None,None,None]
    released=torch.lerp(p[:,:,12:],avg,phase)
    value=torch.lerp(old,released,.94*mix[...,None,None])
    local=matrices(value[...,:2].flatten(-2))
    upper=torch.cat((neck[:,:,None],local[:,:,1:]),2)
    return torch.cat((y[...,:75],upper[...,:2].flatten(-3),y[...,135:]),-1)
