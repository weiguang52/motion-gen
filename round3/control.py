"""A2 with observed history and learned, zero-init support residuals inside each denoiser step."""
import torch
from torch import nn
from round1.adapter import A2, JOINT_GROUPS, inputs
from round1.codec import check
from .intent import EXPRESS, QUIET


def bucket_map(d):
    xyz = [i for i in JOINT_GROUPS for _ in range(3)]
    rot = [i for i in JOINT_GROUPS for _ in range(6)]
    if d == 201:
        return [0]*3+rot+xyz
    check(d == 272, "unexpected feature dimension")
    return [0]*8+xyz+xyz+rot


def condition(x, xt, valid, groups, lengths, state, policy):
    """History is always clean. Remove future support hints from every release."""
    z, ctx, missing, mask = inputs(x, xt, valid, groups, lengths, state, policy)
    b, t, d = x.shape
    time = torch.arange(t, device=x.device)[None]
    observed = (time < lengths[:, None]) & valid
    z = torch.where(observed[..., None], ctx[..., :d], z)
    keep = (policy[:, 1] > .5) & (state[:, 2] > .5) & (lengths > 0)
    anchor = torch.where(keep[:, None, None], ctx[:, :, d:2*d], 0.)
    ctx = torch.cat((ctx[:, :, :d], anchor, ctx[:, :, 2*d:]), -1)
    return z, ctx, missing, mask


def neutral(history, mu, std):
    """Encode stationary root and velocities for the 272 history skip."""
    if history.shape[-1] == 201:
        return history
    out = history.clone()
    out[:, :8] = (out.new_tensor([0., 0., 1., 0., 0., 0., 1., 0.])-mu[:8])/std[:8]
    out[:, 74:140] = -mu[74:140]/std[74:140]
    return out


class Controlled(A2):
    """No fixed future lock. Learn the strength of each correction from the paired data.

    The release condition can learn only a short boundary term. Its support
    anchor is absent. There is no skip for an unobserved or incomplete body.
    """
    def __init__(self, model, backend, rank=32):
        super().__init__(model, backend, rank, motion_double_only=True)
        self.skip = nn.Parameter(torch.zeros(4, 11, 5))
        self.register_buffer("part", torch.tensor(bucket_map(201 if backend == "hy" else 272)),
                             persistent=False)
        self.register_buffer("bounds", torch.tensor([0, 1, 2, 4, 7, 12, 19, 34, 59, 89]),
                             persistent=False)

    def reference(self, ctx, lengths, kind, state, groups, mu, std):
        b, n = groups.shape[:2]
        rows = torch.arange(b, device=groups.device)
        end = (lengths-1).clamp_min(0)
        history = ctx[rows, end, :len(mu)]
        ref = neutral(history, mu, std)
        delta = torch.arange(n, device=rows.device)[None]-lengths[:, None]
        slots = torch.bucketize(delta, self.bounds)
        hold = (state[:, 2] > .5) & ((kind == EXPRESS) | (kind == QUIET))
        complete = groups[rows, end].all(-1) & (lengths > 0)
        use = (delta >= 0) & ((delta < 5) | hold[:, None]) & complete[:, None] & groups.all(-1)
        # Zero at initialization. A signed parameter keeps a gradient at the origin.
        amount = self.skip[kind[:, None], slots].tanh()
        amount = amount + (amount.clamp(0., .997)-amount).detach()
        v = torch.where(use[..., None], amount, 0.)
        return ref[:, None], v.index_select(-1, self.part)

    def correct(self, pred, xt, t, cache):
        ref, g = cache
        if self.backend == "hy":
            remaining = (1.-t.float()).view(-1, 1, 1)
            # Convert the static proposal into the current velocity space. Bound
            # its influence at the final low-noise endpoint.
            goal = (ref-xt)/remaining.clamp_min(1./16)
            g = g*(remaining*4.).clamp_max(1.)
        else:
            goal = ref
        return pred + g*(goal-pred)
