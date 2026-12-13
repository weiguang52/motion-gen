"""Phase requests and the learned terminal velocity share one raw model path."""
import torch

from round3.intent import CHANGE, EXPRESS, QUIET
from .contact import ease
from .reach import horizontal_constraint


def schedule(x, history, order, duration, pose, gain):
    """Partition a 30 Hz interval without running a second motion generator.

    Order -1 reserves the first interval for an expression, then releases
    the seated support. Order +1 requires a raised pelvis before expression.
    Only native local rotations receive the existing learned gesture proposal.
    """
    t = torch.arange(x.shape[1], device=x.device)[None, :]
    delay = torch.div(duration[:, None], 3, rounding_mode="floor")
    wait = torch.where(order[:, None] < 0, delay, 0)
    # Allocate a full phase to the rise, including its original settled tail.
    # Interpolate in 6D. The contact layer projects onto SO(3) and runs FK.
    # Integer quotient and remainder preserve 1:1 sampling outside this branch.
    span = duration[:, None]-1
    width = (span-wait).clamp_min(1)
    loc = (t.minimum(span)-wait).clamp_min(0)*span
    prev = torch.div(loc, width, rounding_mode="floor")
    blend = ((loc-prev*width)/width)[..., None]
    first = x.gather(1, prev[..., None].expand_as(x))
    second = x.gather(1, (prev+1).minimum(span)[..., None].expand_as(x))
    body = torch.lerp(first, second, blend)
    body = torch.where((t < wait)[..., None], history, body)
    early = ease((delay-t)/14.)
    # Translation is relative to the rest pelvis. Use observed height change,
    # not a clock alone. A rise that fails to lift cannot activate this phase.
    up = ease((body[..., 1]-history[..., 1]-.42)/.22)
    late = ease((t-duration[:, None]*.48)/16.)*up
    gate = torch.where(order[:, None] < 0, early, torch.where(order[:, None] > 0, late, 0.))
    mix = gate[..., None]*gain
    arm = body[..., 75:135]
    guided = arm + mix*(pose-arm)
    return torch.cat((body[..., :75], guided, body[..., 135:]), -1)


def terminal(head, x, velocity, clean, valid, cache, guide, order, mu, std, keep):
    """Correct the final Euler velocity, before integration and export.

    Use a fixed 180-frame buffer in both the online graph and offline batch.
    Repeat each example's last valid proposal for right padding. The learned
    finite temporal kernels never access garbage from the invalid tail.
    """
    n = valid[:, 20:].sum(1)
    u = x[:, :180]
    v = velocity[:, :180]
    base = u + v*(1./16.)
    end = torch.arange(180, device=x.device)[None, :].minimum(n[:, None]-1)
    base = base.gather(1, end[..., None].expand_as(base))
    sigma = torch.where(keep, std, 0.)
    y = base * sigma + mu
    last = clean[:, -1:] * sigma + mu
    pose = guide[0][:, :180]*sigma[75:135] + mu[75:135]
    y = schedule(y, last, order, n, pose, guide[1][:, :180])
    release, express, still = [m[:, 0].long() for m in cache[3:6]]
    kind = release*CHANGE + express*EXPRESS + still*QUIET
    future = head(torch.cat((last, y), 1), kind)
    future = horizontal_constraint(y, future, kind, head.plane.rest)
    proposal = torch.where(keep, (future-mu)/std, 0.)
    dv = (proposal-base)*16.
    where = valid[:, 20:200] & (kind[:, None] != 0)
    return torch.cat((v+where[..., None]*dv, velocity[:, 180:]), 1)
