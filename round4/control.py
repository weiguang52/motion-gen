"""Separate continuation support from local semantic velocity. Offline Lite only."""
import torch
from torch import nn

from round1.adapter import A2
from round3.control import bucket_map
from round3.intent import CHANGE, EXPRESS, QUIET
from .geometry import relative


def keep_history(lengths, kind, state, groups):
    """Observed joints only. A partial or absent history cannot provide a support target."""
    b, n = groups.shape[:2]
    ix = torch.arange(b, device=lengths.device)
    end = (lengths-1).clamp_min(0)
    dt = torch.arange(n, device=lengths.device)[None]-lengths[:, None]
    full = groups[ix, end].all(-1) & (lengths > 0)
    live = full[:, None] & groups.all(-1) & (dt >= 0)
    seated = (state[:, 2] > .5)[:, None] & live
    return dt, live, seated & (kind == EXPRESS)[:, None], seated & (kind == QUIET)[:, None], (
        seated & (kind == CHANGE)[:, None])


def isolated(student, teacher, general):
    """Bypass the delta on complete single segments. Keep the student for the auxiliary loss."""
    return torch.where(general[:, None, None], teacher, student)


def velocity_target(goal, x, t):
    return (goal-x)/(1.-t[:, None, None]).clamp_min(1./16.)


class Lite(A2):
    def __init__(self, model):
        super().__init__(model, "hy", rank=32, motion_double_only=True)
        self.skip = nn.Parameter(torch.zeros(4, 11, 5))
        self.register_buffer("part", torch.tensor(bucket_map(201)), persistent=False)
        self.register_buffer("bounds", torch.tensor([0, 1, 2, 4, 7, 12, 19, 34, 59, 89]),
                             persistent=False)
        # The elevation head predicts the translational y latent from the redundant,
        # pelvis-relative leg channels. No ground-plane measurement is an input.
        self.register_buffer("leg", torch.tensor([135+3*j+k for j in (4, 5, 7, 8, 10, 11)
                                                 for k in range(3)]), persistent=False)
        self.elevation = nn.Sequential(nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 32),
                                       nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.elevation[-1].bias, .8)

    def reference(self, ctx, lengths, kind, state, groups):
        dt, live, express, quiet, release = keep_history(lengths, kind, state, groups)
        ix = torch.arange(len(lengths), device=ctx.device)
        ref = ctx[ix, (lengths-1).clamp_min(0), :201]
        p = self.part
        gates = torch.sigmoid(self.skip[kind[:, None], torch.bucketize(dt, self.bounds)])
        # A short velocity boundary for every complete history, including a release.
        # It expires in 12 frames. The persistent seat reference is zero on release.
        u = ((dt+1)/12.).clamp(0., 1.)
        edge = (1.-u.square()*(3.-2.*u))*live
        edge = edge[..., None]*(.96+.039*gates)
        floor, trunk = .55+.43*gates[..., 0], .08+.74*gates[..., 1]
        support = torch.stack((floor, trunk, *torch.zeros_like(gates[..., 2:]).unbind(-1)), -1)
        stay = express[..., None]*support + quiet[..., None]*(.70+.29*gates)
        blend = 1.-(1.-edge)*(1.-stay)
        # Only parent-local head/arm rotations get the semantic teacher proposal.
        # Never copy root, legs or teacher XYZ into the supported motion.
        local = (p >= 2) & (torch.arange(len(p), device=ctx.device) < 135)
        semantic = express[..., None]*local*.94
        return ref[:, None], blend.index_select(-1, p), semantic, release, express, quiet

    def height(self, physical):
        return self.elevation(physical.index_select(-1, self.leg).detach())[..., 0]

    def field(self, raw, x, t, cache, teacher, mu, std, active, rest, *,
              teacher_state=None, use_semantics=True, height=True, reconcile=False):
        """Fuse at every Euler level. No operation is applied after the last integration."""
        ref, blend, sem, release, express, quiet = cache
        r = (1.-t[:, None, None])
        if teacher_state is not None:
            # Convert the parallel native flow's *current* endpoint prediction
            # to a velocity in the supported stream. No finalized clip is spliced.
            teacher = velocity_target(teacher_state+r*teacher, x, t)
        v = raw+sem*(teacher-raw) if use_semantics else raw
        physical = torch.where(active, x+r*v, 0.)*std+mu
        elevation = self.height(physical)
        if height:
            y = (elevation-mu[1])/std[1]
            vy = velocity_target(y[..., None], x[..., 1:2], t)
            a = release[..., None]*(.68*t[:, None, None])
            v = torch.cat((v[..., :1], v[..., 1:2]+a*(vy-v[..., 1:2]), v[..., 2:]), -1)
        v = v+blend*(velocity_target(ref, x, t)-v)
        if reconcile:
            # Within the field only, feed back coherent relative positions for gestures.
            # This modifies no root or rotation channel and never moves the ground.
            q = torch.where(active, x+r*v, 0.)*std+mu
            rel = relative(q, rest)
            z = torch.where(active[135:], (rel-mu[135:])/std[135:], 0.)
            proposal = velocity_target(z, x[..., 135:], t)
            vv = v[..., 135:]+.9*express[..., None]*(proposal-v[..., 135:])
            v = torch.cat((v[..., :135], vv), -1)
        return v, elevation
