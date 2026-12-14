"""Objectives in native noise parameterizations with masked clean-space geometry."""
import torch
import torch.nn.functional as F
from round1.adapter import masked_loss
from round1.codec import PARENTS


def rows6d(x):
    a = F.normalize(x[..., :3], dim=-1, eps=1.e-4)
    b = x[..., 3:] - (x[..., 3:]*a).sum(-1, keepdim=True)*a
    b = F.normalize(b, dim=-1, eps=1.e-4)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -2)


def fk272(v, rest):
    """v2 rotations are rows in a heading-neutral frame. Position 9 is root height."""
    rot = rows6d(v[..., 140:].reshape(*v.shape[:-1], 22, 6))
    zero = v[..., 9]*0.
    p = [torch.stack([zero, v[..., 9], zero], -1)]
    g = [rot[..., 0, :, :]]
    for j, parent in enumerate(PARENTS[1:], 1):
        parent = int(parent)
        p.append(p[parent] + (g[parent] @ (rest[j]-rest[parent])[:, None]).squeeze(-1))
        g.append(g[parent] @ rot[..., j, :, :])
    return torch.stack(p, -2)


def _robust(error, mask):
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=1.)
    mask = mask.expand_as(loss)
    return loss.masked_fill(~mask, 0.).sum()/mask.sum().clamp_min(1)


def losses(pred, target, clean, xt, time, future_mask, lengths, valid, stream):
    """Do not back-propagate through any missing, historical or padded target."""
    mask = future_mask & stream.active
    native = masked_loss(pred, target, mask)
    xhat = (xt + (1.-time[:, None, None])*pred) if pred.shape[-1] == 201 else pred
    # Before the seam use observed frames exactly. Missing channels contribute
    # neither anchors nor targets. Geometry is evaluated only on complete frames.
    err = torch.where(mask, xhat-clean, 0.)
    u = torch.arange(clean.shape[1], device=clean.device)[None]-lengths[:, None]
    prev = torch.zeros_like(mask)
    prev[:, 1:] = mask[:, :-1]
    full = valid & future_mask.all(-1)
    # No seam for a censored or absent previous frame. Our random interval
    # masks begin in the future. Local clips have no prefix.
    seam = ((u >= 0) & (u < 4) & (lengths[:, None] > 0))[..., None]
    dv = err - torch.roll(err, 1, 1)
    edge_mask = seam & mask & (prev | (u == 0)[..., None])
    velocity = _robust(dv/.18, edge_mask)
    position = _robust(err/.22, seam & mask)
    zero = native.new_zeros(())
    geometry = yaw = zero
    if pred.shape[-1] == 272:
        x = torch.where(full[..., None], xhat, 0.)*stream.std + stream.mu
        y = torch.where(full[..., None], clean, 0.)*stream.std + stream.mu
        point = x[..., 8:74].reshape(*x.shape[:2], 22, 3)
        geometry = _robust((point-fk272(x, stream.rest))/.04, full[..., None, None])
        # Sine of relative yaw. Keep legitimate turns via the observed target
        # instead of imposing a zero angular velocity on every sequence.
        diff = x[..., 4]-y[..., 4]
        run = torch.cumsum(diff*full, dim=1)
        yaw = (_robust(diff/.035, full) + .35*_robust(run/.40, full))
    total = native + .045*velocity + .022*position + .04*geometry + .018*yaw
    return total, torch.stack((native, velocity, position, geometry, yaw)).detach()
