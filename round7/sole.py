"""Exact vertical LBS for the 2,892 foot-owned vertices of the HY display body."""
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from round1.codec import check, sha256
from round4.geometry import relative
from round6.contact import context_mean, ease
from round6.plane import SOURCE, expmap, geometry, mv, rot


def template():
    rest, joints, _ = geometry()
    base = Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    def data(key, n, dtype=np.float32):
        path = base/(key+".bin")
        check(sha256(path) == SOURCE[key], "wrong mesh")
        return np.fromfile(path, dtype).reshape(-1, n)
    ids = data("skinIndice", 4, np.uint16)
    weights = data("skinWeights", 4)
    vertices = data("v_template", 3)
    owned = ids[np.arange(len(ids)), weights.argmax(1)]
    legs, cloud = [], []
    for side in range(2):
        hip, knee, ankle, toe = np.array([1,4,7,10])+side
        legs.append([joints[i]-joints[j] for i, j in ((hip,0), (knee,hip), (ankle,knee))])
        match = (owned == ankle) | (owned == toe)
        offsets = vertices[match]
        a, b = [(weights[match]*(ids[match]==index)).sum(1,keepdims=True) for index in (ankle,toe)]
        check(len(a) == 1446 and np.max(np.abs(a+b-1.)) < 2e-6, "invalid foot partition")
        # y_v = ankle_y + up_ankle A_v + up_toe B_v.
        cloud.append(np.column_stack([a*(offsets-joints[ankle])+b*(joints[toe]-joints[ankle]),
                                      b*(offsets-joints[toe])]).T)
    return rest, np.stack(legs, 1), np.stack(cloud)


class Sole(nn.Module):
    def __init__(self, assets):
        super().__init__()
        for key, value in zip(("rest", "bone", "skin"), assets):
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32), persistent=False)

    def measure(self, q, trans_y):
        vertical = q[...,0,1,:].unsqueeze(-2)
        hip_y = (trans_y+self.rest[0,1])[...,None]+(vertical*self.bone[0]).sum(-1)
        up = mv(vertical, q[...,1:3,:,:])
        shin = q[...,4:6,:,:]
        lever = self.bone[1]+(shin @ self.bone[2].unsqueeze(-1)).squeeze(-1)
        ankle = hip_y+(up*lever).sum(-1)
        a = mv(mv(up, shin), q[...,7:9,:,:])
        b = mv(a, q[...,10:12,:,:])
        axes = torch.cat([a,b], -1).transpose(1,2)
        low = (axes @ self.skin).amin(-1).transpose(1,2)+ankle
        return low, up, lever, ankle

    def adjust(self, q, up, lever, change):
        # Differential of ankle height w.r.t. local hip and knee rotation.
        hip, shin, foot = [q[..., k:k+2,:,:] for k in (1,4,7)]
        thigh_axis = torch.cross(lever, up, dim=-1)
        lower_axis = torch.cross(self.bone[2].expand_as(up), mv(up, shin), dim=-1)
        den = thigh_axis.square().sum(-1)+.65*lower_axis.square().sum(-1)
        scale = change/(den+.085**2)
        a = torch.cat([thigh_axis, .65*lower_axis], -1)*scale[..., None]
        # Limit each step smoothly and continuously as a leg straightens.
        a = a/(1.+(a.square().sum(-1,keepdim=True)/.195**2)).sqrt()
        a = context_mean(a.flatten(-2), 4, 1.65).unflatten(-1, (2,6))
        d1, d2 = expmap(a[..., :3]), expmap(a[..., 3:])
        adjusted = shin @ d2
        # Counter-rotate the ankle, preserving world orientation of both foot links.
        ankle = (d1 @ adjusted).transpose(-1,-2) @ (shin @ foot)
        return torch.cat((q[...,:1,:,:], hip@d1, q[...,3:4,:,:], adjusted, q[...,6:7,:,:],
                          ankle, q[...,9:,:,:]), -3)

    def project(self, seq, n):
        # Repeat valid endpoints before every temporal convolution. No changes to history.
        time = torch.arange(seq.shape[1], device=seq.device)[None]
        index = time.minimum(n[:,None]-1)
        safe = seq.gather(1,index[...,None].expand_as(seq))
        y = safe[...,1]
        q = rot(safe)
        low, up, lever, _ = self.measure(q, y)
        # Only the new frames may move. Spread existing depth over the first few
        # frames so an already intersecting observation is not a hard pose jump.
        entry = .46 + .54*ease(time/5.)
        target = low + (.003-low).clamp_min(0.)*entry[...,None]
        for _ in range(2):
            q = self.adjust(q, up, lever, (target-low).clamp_min(0.))
            low, up, lever, _ = self.measure(q, y)
        # Near full extension the joint Jacobian loses rank. Use a smooth,
        # local residual in pelvic height only where the articulated solve cannot reach.
        gap = (target-low).amax(-1,keepdim=True).clamp_min(0.)
        lift = context_mean(gap, 5, 1.9)
        lift = torch.maximum(lift, gap-.006).clamp_max(.075)
        root = torch.cat([safe[...,:1],y[...,None]+lift,safe[...,2:3]],-1)
        pose = torch.cat((root,q[...,:2].flatten(-3)),-1)
        proposed = torch.cat((pose, relative(pose,self.rest)), -1)
        return torch.where((time<n[:,None])[...,None],proposed,seq)
