"""One denoiser evaluation per ODE level. These modules have no teacher handle."""
import torch
from torch import nn
import torch.nn.functional as F

from round4.control import Lite, velocity_target
from round4.geometry import matrices, relative
from .text import DIM


class Articulation(nn.Module):
    """Learn text-dependent harmonics and per-joint relevance on training pairs.

    Keys are frozen *language* features. The model stores no sequence, motion lookup
    or action switch. Timing and local coefficients are shared across all phrases.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("keys", torch.zeros(20, DIM*2))
        self.net = nn.Sequential(nn.Linear(20, 96), nn.SiLU(), nn.Linear(96, 128),
                                 nn.SiLU(), nn.Linear(128, 3*60+10))

    @staticmethod
    def inputs(sentence, words):
        s = F.normalize(sentence.reshape(-1, DIM).float(), dim=-1)
        return torch.cat((s*(.78**.5), words*(.22**.5)), -1)

    @torch.no_grad()
    def set_keys(self, sentence, words):
        self.keys.copy_(self.inputs(sentence, words))

    def forward(self, sentence, words):
        similarity = self.inputs(sentence, words) @ self.keys.T
        weights = (similarity*64.).softmax(-1)
        value = self.net(weights*3.)
        return value[:, :180].reshape(-1, 3, 60), value[:, 180:], similarity, weights

    @staticmethod
    def synthesize(coeff, logits, confidence, time, noise):
        # Offset and rate jitter use the same utterance noise, independent of labels.
        clock = time.float().expand(noise.shape[0], -1)
        scale = 32.+3.*torch.tanh(noise[:, 0, 75:76])
        phase = ((clock-16.)*(2.*torch.pi/scale)
                 +.55*torch.tanh(noise[:, 0, 80:81])+.16*torch.sin(.103*clock))
        basis = torch.stack((torch.ones_like(clock), phase.cos(), (2.*phase).cos()), -1)
        local = (basis @ coeff).reshape(*clock.shape, 10, 6)
        pose = matrices(local)[..., :2].reshape(*clock.shape, 60)
        ramp = ((clock-3.)/18.).clamp(0., 1.)
        ramp = ramp.square()*(3.-2.*ramp)
        prob = torch.sigmoid(logits).repeat_interleave(6, -1)
        gain = confidence[:, None, None]*ramp[..., None]*prob[:, None]
        return pose, gain

    def guide(self, sentence, words, simple, time, noise, mu, scale, enabled):
        coeff, logits, similarity, weights = self(sentence, words)
        confidence = ((similarity.amax(-1)-.50)/.20).clamp(0., 1.)
        confidence = confidence * simple.float() * ((weights.amax(-1)-.40)/.36).clamp(0., 1.)
        pose, gain = self.synthesize(coeff, logits, confidence, time, noise)
        loc = slice(75, 135)
        return torch.where(enabled[loc], (pose-mu[loc])/scale[loc], 0.), gain*enabled[loc]


def advance_upper(raw, x, t, guide, express):
    """An internal velocity residual. It cannot change pelvis, legs, torso or XYZ."""
    if guide is None:
        return raw
    pose, gain = guide
    center = raw[..., 75:135]
    residual = velocity_target(pose, x[..., 75:135], t)-center
    # Defer to the student's own detail near the final (low-noise) endpoint.
    amount = gain*express[..., None]*(.87*(1.-t[:, None, None]).sqrt())
    return torch.cat((raw[..., :75], center+amount*residual, raw[..., 135:]), -1)


class Student(Lite):
    def __init__(self, model):
        super().__init__(model)
        self.articulation = Articulation()

    def velocity(self, raw, x, t, cache, mu, std, active, rest, *, guide=None, reconcile=False):
        ref, blend, _, release, express, quiet = cache
        v = advance_upper(raw, x, t, guide, express)
        remaining = 1.-t[:, None, None]
        physical = torch.where(active, x+remaining*v, 0.)*std+mu
        elevation = self.height(physical)
        vy = velocity_target(((elevation-mu[1])/std[1])[..., None], x[..., 1:2], t)
        a = release[..., None]*(.68*t[:, None, None])
        v = torch.cat((v[..., :1], v[..., 1:2]+a*(vy-v[..., 1:2]), v[..., 2:]), -1)
        # When the actual legs have moved slightly, the frozen late-level
        # inverse (1-t) can amplify discrepancies by 16. Bound its gain on legs
        # only. Keep the short boundary for arms and the full release unchanged.
        seated = (express | quiet)[..., None] & (self.part == 0)
        gain = torch.where(seated, blend*(remaining*3.5).clamp_max(1.), blend)
        v = v+gain*(velocity_target(ref, x, t)-v)
        if reconcile:
            q = torch.where(active, x+remaining*v, 0.)*std+mu
            rel = relative(q, rest)
            z = torch.where(active[135:], (rel-mu[135:])/std[135:], 0.)
            proposal = velocity_target(z, x[..., 135:], t)
            vv = v[..., 135:]+.9*express[..., None]*(proposal-v[..., 135:])
            v = torch.cat((v[..., :135], vv), -1)
        return v, elevation
