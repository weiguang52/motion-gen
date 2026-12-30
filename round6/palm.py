"""Smooth one-sided, capped wrist adjustment. No wrist-centre or other FK changes."""
import torch
from torch.nn.functional import normalize

from round3.intent import EXPRESS, QUIET
from round4.geometry import matrices
from .contact import context_mean, ease
from .plane import expmap, rot


def clearance(sequence, previous, kind, plane):
    q = rot(sequence)
    # Smooth only the wrists at entry. The prompt, elbows, shoulders, legs
    # and all 22 joint centres retain their original coordinates.
    prev = rot(previous)[...,20:22,:,:]
    t = torch.arange(1, 1+q.shape[1],device=q.device)
    observed = prev.expand(-1, 9, -1, -1, -1)
    curve = torch.cat([observed, q[...,20:22,:,:]],1).flatten(-3)
    smooth = context_mean(curve, 9, 3.1)[:,9:].unflatten(-1,(2,3,3))
    transition = ease((37.-t)/14.) * (kind == EXPRESS)[:,None]
    wrists = torch.lerp(q[...,20:22,:,:], smooth, transition[...,None,None,None])
    wrists = matrices(wrists[...,:2].flatten(-2))
    q = torch.cat([q[...,:20,:,:],wrists],-3)
    points, axes, _ = plane.arms(q, sequence[..., 1])
    wrist = points[..., -1, 1]
    up = axes[..., -1, :]
    cloud = plane.hand
    # Pick the low edge of each hand continuously, not an unstable single vertex.
    projection = (up[..., None, :]*cloud).sum(-1)
    weight = (-projection/.007).softmax(-1)
    v = (weight[..., None]*cloud).sum(-2)
    reach = v.norm(dim=-1).clamp_min(.02)
    actual = (up*v).sum(-1)
    direction = normalize(torch.cross(v, up, dim=-1), dim=-1, eps=.015)
    def latitude(d):
        return torch.asin((d/reach).clamp(-.998,.998))
    angle = (latitude(.002-wrist)-latitude(actual)).clamp(0.,.88)
    delta = (direction*angle[...,None]).flatten(-2)
    delta = context_mean(delta, 10, 3.8).unflatten(-1,(2,3))
    # Raise gradually from the observed posture. No support changes on rises.
    quiet = kind == QUIET
    scale = ease(t[None,:]/torch.where(quiet[:,None],26.,15.))
    now = q[...,20:22,:,:]
    adjusted = now @ expmap(delta*scale[...,None,None])
    distance = ((adjusted-prev).square().sum((-2,-1))*.125+1.e-8).sqrt()
    # Chord distance sin(theta/2); cap quiet motion relative to the last observation.
    gain = (.145/distance).clamp_max(1.)
    still = prev+(adjusted-prev)*gain[...,None,None]
    still = matrices(still[...,:2].flatten(-2))
    final = torch.where(quiet[:,None,None,None,None],still,adjusted)
    six = final[...,:2].flatten(-3)
    result = torch.cat((sequence[..., :123],six,sequence[...,135:]),-1)
    return torch.where((quiet | (kind == EXPRESS))[:,None,None],result,sequence)


def window(seq, prev, kind, plane, n):
    """Repeat the final valid sample to prevent a padded tail affecting wrist speed."""
    t = torch.arange(seq.shape[1], device=seq.device)[None, :]
    index = t.minimum(n[:,None]-1)
    safe = seq.gather(1, index[...,None].expand_as(seq))
    y = clearance(safe, prev, kind, plane)
    return torch.where((t < n[:,None])[...,None], y, seq)
