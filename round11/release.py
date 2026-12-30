"""Defer the arm boundary to a single intrinsic transport inside the final Euler interval.

The sampler keeps its support, text and stochastic state. No action label, timer
for a gesture, motion retrieval, post-export filtering or second trajectory.
"""
import torch
import torch.nn.functional as F

from round1.codec import check
from round4.geometry import matrices, relative

# Local channels of joints 12..21. The neck and head are not arms.
ARMS = (False, True, True, False, True, True, True, True, True, True)


def lift(m):
    """Stable SO(3) -> scalar-first unit quaternion, including pi rotations."""
    a, b, c, d, e, f, g, h, i = m.flatten(-2).unbind(-1)
    # Four rows of 4 q q^T. The row with largest diagonal has norm >= 2.
    v = torch.stack((1+a+e+i, h-f, c-g, d-b,
                     h-f, 1+a-e-i, b+d, c+g,
                     c-g, b+d, 1-a+e-i, f+h,
                     d-b, c+g, f+h, 1-a-e+i), -1).unflatten(-1, (4, 4))
    row = v.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
    return F.normalize(v.gather(-2, row[..., None].expand(*row.shape, 4)).squeeze(-2), dim=-1)


def log_lift(q):
    vec = q[..., 1:]
    r = vec.norm(dim=-1, keepdim=True)
    return vec*(2.*torch.atan2(r, q[..., :1])/r.clamp_min(1.e-7))


def rotation(z):
    # Half angle sinc is regular at the identity. Use it also for tiny history steps.
    a = z.norm(dim=-1, keepdim=True)*.5
    u = .5*torch.sinc(a/torch.pi)*z
    w = a.cos().squeeze(-1)
    x, y, b = u.unbind(-1)
    return torch.stack((1-2*(y*y+b*b), 2*(x*y-w*b), 2*(x*b+w*y),
                        2*(x*y+w*b), 1-2*(x*x+b*b), 2*(y*b-w*x),
                        2*(x*b-w*y), 2*(y*b+w*x), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))


def connect(prior, target, incoming=True):
    """A cubic in a continuous lift of the *moving* target, not a 6D chord.

    [batch, 2 or K, joints, 3, 3]. The initial and final tangent of
    smoothstep are zero. The incoming Hermite term is 0 at both ends and
    has zero derivative at the far end. Sign selection is for the path,
    not independent per frame (a common source of flips around pi).
    """
    k = target.shape[1]
    last = prior[:, -1:]
    s = (torch.arange(k, device=target.device, dtype=target.dtype)+1.).view(1, k, 1, 1)/k
    w = s*s*(3.-2.*s)
    q = lift(last.transpose(-1, -2)@target)
    d = (q[:, 1:]*q[:, :-1]).sum(-1, keepdim=True)
    consecutive = torch.cat((torch.ones_like(q[:, :1, :, :1]), torch.where(d < 0., -1., 1.)), 1)
    q = q*consecutive.cumprod(1)
    sign = (q[..., :1]*w*(1.-w)).sum(1, keepdim=True)
    lifted = torch.where(sign < 0., -q, q)
    delta = w*log_lift(lifted)
    if incoming:
        start = lift(prior[:, :1].transpose(-1, -2)@last)
        v = log_lift(torch.where(start[..., :1] < 0., -start, start))
        delta = delta+(k*s*(1.-s).square())*v
    out = last@rotation(delta)
    return torch.cat((out[:, :-1], target[:, -1:]), 1)


class Boundary:
    """Delegate the unmodified prefix and fusion code, replacing one boundary."""
    def __init__(self, field, horizon=18, incoming=True):
        check(2 <= horizon <= 20, "release exceeds the shortest supported future")
        self.field = field
        self.horizon = horizon
        self.incoming = incoming
        self.mask = torch.tensor(ARMS, device=field.part.device).repeat_interleave(6)

    def __getattr__(self, name):
        return getattr(self.field, name)

    def conditions(self, clean, valid, plans, sentence, strength=1.):
        aux, ctx = self.field.conditions(clean, valid, plans, sentence, strength)
        ref, blend = aux[:2]
        # History anchor stays live at every level for the lower body and torso.
        # Only expressed arms are released. The separate missing-side prior remains.
        active = aux[4][:, :1] | aux[9][:, None]
        select = active[..., None] & self.mask
        arm = torch.where(select, 0., blend[..., 75:135])
        free = torch.cat((blend[..., :75], arm, blend[..., 135:]), -1)
        return (ref, free, *aux[2:], clean[:, -2:, 75:135], select), ctx

    def velocity(self, raw, x, t, aux, mu, std, keep, rest):
        return self.field.velocity(raw, x, t, aux[:-2], mu, std, keep, rest)

    def terminal(self, x, v, aux, mu, std, keep):
        k = self.horizon
        scale = torch.where(keep, std, 0.)
        before, select = aux[-2:]
        past = before*scale[75:135]+mu[75:135]
        clean = x[:, :k]+v[:, :k]/16.
        y = clean*scale+mu
        prior = matrices(past.unflatten(-1, (10, 6)))
        tgt = matrices(y[..., 75:135].unflatten(-1, (10, 6)))
        local = connect(prior, tgt, self.incoming)[..., :2].flatten(-3)
        axes = torch.where(select, local, y[..., 75:135])
        # Make the changed endpoint coherent for downstream support/contact code.
        frame = torch.cat((y[..., :75], axes, y[..., 135:]), -1)
        rel = relative(frame, self.field.head.plane.rest)
        new = torch.cat((frame[..., :135], rel), -1)
        changed = torch.cat((torch.zeros_like(keep[:75]) & select[..., :1], select,
                             torch.ones_like(keep[135:]) & select.any(-1, keepdim=True)), -1)
        dv = torch.where(changed & keep, ((new-mu)/std-clean)*16., 0.)
        corrected = torch.cat((v[:, :k]+dv, v[:, k:]), 1)
        return self.field.terminal(x, corrected, aux[:-2], mu, std, keep)
