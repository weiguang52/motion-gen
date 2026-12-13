"""Temporal contact head for the last Euler velocity, trained on frozen Lite proposals."""
import torch
from torch import nn
from torch.nn import functional as F

from round3.intent import CHANGE, QUIET, EXPRESS
from round4.geometry import matrices, relative
from .plane import Plane, expmap, rot


def ease(x):
    v = x.clamp(0., 1.)
    return v*v*(3. - 2.*v)


def context_mean(x, radius, sigma):
    # B,T,C, independent of channel count. No values from adjacent batch items.
    idx = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    kernel = torch.softmax(-.5*(idx/sigma)**2, 0)
    value = x.transpose(1, 2)
    shape = value.shape
    padded = F.pad(value.reshape(-1, 1, shape[2]), (radius, radius), mode="replicate")
    return F.conv1d(padded, kernel[None, None]).reshape(shape).transpose(1, 2)


class ContactVelocity(nn.Module):
    """One shared arm network in anatomical coordinates, with learned release bandwidth.

    A frozen 16-level sampler supplies the endpoint proposal. The only new prediction
    is a residual in the final flow velocity. The same layer is used for training,
    raw sampling, and the captured graph. No reference poses at inference.
    """
    def __init__(self, geometry):
        super().__init__()
        self.plane = Plane(*geometry)
        self.release = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 3))
        # Local up directions, both rigs' joint heights, hand proxy, arm pose,
        # pelvis height, speed, phase, time from the known boundary.
        self.contact = nn.Sequential(nn.Linear(45, 80), nn.SiLU(), nn.Linear(80, 64),
                                     nn.SiLU(), nn.Linear(64, 9))
        nn.init.normal_(self.contact[-1].weight, std=.001)
        nn.init.zeros_(self.contact[-1].bias)
        self.register_buffer("mirror", torch.tensor([[1.,1.,1.], [-1.,1.,1.]]), persistent=False)

    def bandwidth(self, x, rise):
        """A local, time-varying bandwidth, only when support is released."""
        q = rot(x)
        flat = q[..., :2].flatten(-3)
        pose = torch.cat([x[..., :3], flat], -1)
        dv = (pose[:, 1:]-pose[:, :-1]).abs()
        rates = torch.stack([dv[..., 1]*30., dv[..., :3].amax(-1)*20.,
                             dv[..., 3:75].amax(-1)*4., dv[..., 75:].amax(-1)*4.,
                             dv[..., 3:].mean(-1)*15., x[:, 1:, 1], x[:, 1:, 1]-x[:, :1, 1]], -1)
        # Read the boundary from the last observed pose, never a hidden history channel.
        coef = self.release(context_mean(rates, 5, 2.5)).sigmoid()
        coef = (.35+.647*coef)*rise[:, None, None]
        # Use smaller receptive fields for the lower body to preserve footholds.
        upper = context_mean(pose[..., 75:], 11, 3.9)
        lower = context_mean(pose[..., :75], 7, 2.4)
        delta = torch.cat((lower, upper), -1)[:, 1:] - pose[:, 1:]
        gain = torch.cat([coef[..., i:i+1].expand(-1, -1, n) for i, n in enumerate((3, 72, 60))], -1)
        adjusted = pose[:, 1:] + delta*gain
        return adjusted[..., :3], matrices(adjusted[..., 3:].unflatten(-1, (22, 6)))

    def revise(self, x, kind):
        # Input is exactly one last known sample followed by the future proposal.
        rise, quiet, active = kind == CHANGE, kind == QUIET, kind == EXPRESS
        root, q = self.bandwidth(x, rise)
        h = root[..., 1]
        pts, axes, fingers = self.plane.arms(q, h)
        wrist = pts[..., 3, :].amin(-1)
        side = self.mirror[:, None, :]
        basis = (axes*side).flatten(-2)
        arm = q[..., 16:22, :, :].unflatten(-3, (3, 2)).transpose(-4, -3)
        symmetric = arm * side[..., None] * side[..., None, :]
        timeline = torch.arange(1, h.size(1)+1, device=x.device, dtype=x.dtype)[None]
        phase = ease(timeline / torch.where(quiet[:, None], 23., 8.))
        speed = F.pad(h[:, 1:]-h[:, :-1], (1, 0)) * 25.
        ctx = torch.stack([h, speed, rise[:, None].expand_as(h),
                           quiet[:, None].expand_as(h), phase, active[:, None].expand_as(h)], -1)
        features = torch.cat([basis, pts.flatten(-2)*3., fingers[..., None]*4.,
                              symmetric[..., :2].flatten(-3), ctx[:, :, None].expand(-1,-1,2,-1)], -1)
        delta = self.contact(features).unflatten(-1, (3, 3))
        # Do not spend a free arm's range of motion on the support arm.
        clearance = torch.minimum(wrist-.035, fingers)
        near = ease((.108-clearance)/.116)
        limit = torch.where(quiet[:, None], .115, .92)
        move = delta.tanh()*limit[..., None, None, None]
        # Rotation vectors are axial, so mirror y and z in the right arm.
        move = move * side * side[..., :1]
        move = move * (near * phase[..., None])[..., None, None]
        move = context_mean(move.flatten(-3), 6, 2.35).unflatten(-1, (2, 3, 3))
        updated = arm @ expmap(move)
        replacement = updated.transpose(-4, -3).flatten(-4, -3)
        q = torch.cat([q[..., :16, :, :], replacement], -3)
        return root, q, move

    def forward(self, x, kind):
        root, q, _ = self.revise(x, kind)
        value = torch.cat([root, q[..., :2].flatten(-3), x[:, 1:, 135:]], -1)
        xyz = relative(value, self.plane.rest)
        value = torch.cat([value[..., :135], xyz], -1)
        enabled = (kind == CHANGE) | (kind == QUIET) | (kind == EXPRESS)
        return torch.where(enabled[:, None, None], value, x[:, 1:])
