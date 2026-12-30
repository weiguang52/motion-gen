"""Measure local bouts on measured limbs. No text, frequency label or reference trajectory."""
import torch
from round6.contact import context_mean
from round7.kinetic import features


def dynamics(x,m,valid,rig):
    xyz,use=features(x,m,rig)
    wrist=xyz[...,18:24].unflatten(-1,(2,3))
    shoulder=xyz[...,6:12].unflatten(-1,(2,3))
    arm=wrist-shoulder
    head=wrist-(rig[15]-rig[9])
    # Distances are also scalars. Two coordinated hands can move without
    # changing hand separation; clamping that invariant would be incorrect.
    a=torch.cat((xyz[...,:6],arm.flatten(-2),xyz[...,30:32],head.norm(dim=-1)),-1)
    mask=torch.cat((use[:,:6],use[:,18:24],use[:,30:32],m[:,1:3]),-1)
    n=valid.sum(1)
    ix=torch.arange(a.shape[1],device=x.device)
    edge=ix.minimum(n[:,None]-1)[:,:,None].expand_as(a)
    y=context_mean(a.gather(1,edge),3,1.05).gather(1,edge)
    # Continuous support over the working region. Each hand compared to its
    # own shoulder and elbow, no floor height, lower body or action tags.
    elbows=xyz[...,12:18].unflatten(-1,(2,3))
    live=torch.sigmoid((arm[...,1]+.18)/.08)*torch.sigmoid(
            (wrist[...,1]-elbows[...,1]+.04)/.07)
    visibility=torch.cat((torch.ones_like(a[...,:6]),live.repeat_interleave(3,-1),
                 live.prod(-1,keepdim=True).expand(-1,-1,2),live),-1)
    lags=torch.tensor([3,5,7,10,13,17,21],device=a.device)[:,None]
    i=ix[None,:]
    def at(v,index):
        return v[:,index.clamp_max(len(ix)-1)]
    # Multi-scale signed excursions. min(+d,-d,+d) and its opposite
    # check a *local return*, including a gradient on incomplete reversals.
    u=at(y,i+lags)
    v=at(y,i+2*lags)
    w=at(y,i+3*lags)
    d0=u-y[:,None]
    d1=v-u
    d2=w-v
    forward=torch.minimum(d0,-d1).minimum(d2)
    reverse=torch.minimum(-d0,d1).minimum(-d2)
    inside=(i+3*lags<n[:,None,None])[...,None]
    active=(at(visibility,i+lags)*at(visibility,i+2*lags)+.001).sqrt()
    local=forward.maximum(reverse)*(.16+.84*active)
    wt=inside*active
    # Robust strong excursions and density. Keep absolute distance in m
    # and natural time in frames. No adjustment of source frame rates.
    prop=local.masked_fill(~inside,-1.)
    strong=prop.flatten(1,2).topk(5,dim=1).values.mean(1)
    rms=((local.relu().square()*wt).sum(2)/wt.sum(2).clamp_min(2.)+.0005**2).sqrt()
    scale=lags[:,0].float()[None,:,None]
    count=((rms/scale).sum(1))
    weights=valid[...,None]*visibility
    vis=weights.sum(1).clamp_min(.1)
    center=(weights*y).sum(1)/vis
    amount=(vis/n[:,None]).clamp_max(1.)
    extent=((weights*(y-center[:,None]).square()).sum(1)/vis+.002**2).sqrt()
    def limit(z):
        logits=(z/.025).masked_fill(~valid[...,None],-1.e3)
        return (z*logits.softmax(1)).sum(1)
    low=-limit(-y)
    high=limit(y)
    # A shared temporal distribution, with different salience per observed
    # channel learned only from real supervision during library construction.
    return torch.stack([strong,count,extent,center,amount,low,high],1),mask


def target(y,used):
    """Robust order statistics. Salience is empirical, never matched to a verb."""
    sorted_=y.sort(0).values.flatten(1)
    edges=torch.linspace(0.,4.,len(y)+1,device=y.device)
    ranks=(edges[None]-torch.arange(4,device=y.device)[:,None]).clamp(0.,1.)
    values=(ranks.diff()@sorted_).reshape(4,*y.shape[1:])
    med=.5*(values[1]+values[2])
    strength=med[0].clamp_min(0.)
    rate=med[1]
    height=med[6]-med[5]
    p=(strength/(.045+.38*height)).clamp(0.,1.)
    salience=p*torch.sigmoid((strength-.022)/.008)
    rel=(salience/salience.max().clamp_min(.09)).pow(1.5)
    regular=(rate/(.006+rate)).clamp(0.,1.)
    w=(.06+rel*(.5+regular))*used[0]
    gain=torch.stack([w*2.,w*2.,.15+w*.5,.15+w*.2,.13+w*.3,.22+w*.25,.22+w*.25])
    gain*=used[0]
    # Shrink nuisance extremes. When observations consistently return,
    # preserve the motion of a typical active example even in the lower tail.
    low=.25*values+.75*med
    reliable=(.9*med+.1*values[3])
    tail=torch.maximum(low[:2,:2],reliable[:2])
    low[:2,:2]=tail
    scale=torch.stack([strength+.029,rate+.006,med[2]+.025,*[
                  torch.full_like(p,k) for k in (.11,.24,.10,.10)]])
    factor=gain/gain.sum().clamp_min(1.e-5)
    return low,scale,factor


def distance(pred,ref,scale,w):
    z=(pred-ref)/scale
    # Pseudo-Huber with extra pressure on missing movements, bounded gradient.
    robust=(torch.sqrt(z.square()+.12**2)-.12)
    robust=torch.cat((robust[:,:2]*torch.where(z[:,:2]<0.,1.52,1.),robust[:,2:]),1)
    return (robust*w).sum((1,2)).mean()
