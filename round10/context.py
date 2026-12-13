"""Full-window conditioning for the same arm flow, trained on complete active intervals."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from round1.codec import sha256
from .field import Observations, recipe as previous


class CoreObservations(Observations):
    def __init__(self, net, seed):
        super().__init__(net, seed)
        self.summary.update(window="annotated_interval")
        self.draw = Intervals(self.draw)


class Intervals:
    def __init__(self, sampler):
        self.sampler = sampler

    def select(self):
        # Don't teach a return to idle when the annotation ends at the hold.
        # Same rule for every donor, no time warping, tiling or generated targets.
        out = []
        for i, start, length in self.sampler.select():
            a, b = self.sampler.rows[i]["core"]
            lo, hi = max(a, start), min(b, start+length)
            out.append((i, lo, hi-lo))
        return out


class ContextField(nn.Module):
    """Shared text-conditioned channel mixing on local and global temporal features.

    No motion samples, per-action parameters or time profiles are kept at inference.
    The original flow and new velocity both use the same noisy input and level.
    """
    def __init__(self, prior):
        super().__init__()
        self.prior = prior.requires_grad_(False)
        self.net = nn.Sequential(nn.LayerNorm(200), nn.Linear(200, 192), nn.SiLU(),
                                 nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 240))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @property
    def keys(self):
        return self.prior.keys

    @property
    def parts(self):
        return self.prior.parts

    @property
    def arm(self):
        return self.prior.arm

    @property
    def language(self):
        return self.prior.language

    def forward(self, x, t, ctx, parts, valid):
        v = self.prior(x, t, ctx, parts, valid)
        weight = (parts*self.arm).repeat_interleave(6, -1)[:, None]
        live = valid[..., None].to(x.dtype)
        ti = t[:, None]
        rem = 1.-ti[:, :, None]
        features = (x+rem*v)*weight*live
        joint = features.sum(1)/live.sum(1).clamp_min(1.)
        condition = torch.cat((ctx, parts, ti*4., (1.-ti)*4., joint), -1)
        a, b, c, d = self.net(condition)[:, None].chunk(4, -1)
        # Mask counts are independent of diffusion time, text and action.
        pool = F.avg_pool1d(torch.cat((features, live), -1).transpose(1, 2), 15, 1, 7).transpose(1, 2)
        nearby = pool[..., :-1]/pool[..., -1:].clamp_min(1.e-6)
        center = joint[:, None]
        change = a + b*center + c*(center-features) + d*(nearby-features)
        return v+weight*live*change/rem.clamp_min(1./16.)


def recipe():
    return dict(previous(), **{k: sha256(Path(__file__).with_name(k+".py"))
                               for k in ("context", "refine")})
