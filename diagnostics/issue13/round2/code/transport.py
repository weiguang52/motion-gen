"""A time adjustment after rotation smoothing, before mesh placement/FK.

Keep one sampled path. The transport uses the predicted rotations only and a
common progress coordinate for both arms. It does not generate an endpoint.
"""

import math
import torch
from round11.release import lift, log_lift, rotation

# Angular travel per 30 Hz interval; calibrated below the 1000 deg/s gate.
RAD_PER_FRAME = math.radians(21.0)
PREFIX_SAFE = 18


def log_shortest(r):
    q = lift(r)
    return log_lift(torch.where(q[..., :1] < 0.0, -q, q))


def at(x, i):
    return x.gather(1, i[..., None, None, None].expand(-1, -1, x.size(2), 3, 3))


def bounded(q, n, enabled):
    """Monotone time warp with the same first/last poses, valid frames only."""
    # First 18 frames belong to b18. Start from the last of them.
    a = q[:, PREFIX_SAFE - 1 :, 16:22]
    B, L = a.shape[:2]
    last = (n - PREFIX_SAFE).clamp(1, L - 1)
    ticks = torch.arange(L, device=q.device).view(1, L)
    # The maximum of the two shoulder arcs bounds both. Elbows/wrists use
    # the same interpolation times, preserving inter-joint coordination.
    motion = a[:, 1:, :2]
    step = log_shortest(a[:, :-1, :2].transpose(-1, -2) @ motion).norm(dim=-1).amax(-1)
    live = ticks[:, 1:] <= last[:, None]
    step = torch.where(live, step.clamp_min(1.0e-4), 0.0)
    arc = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(-1)], 1)
    total = arc[:, -1:]
    cap = (total / last[:, None]).clamp_min(RAD_PER_FRAME)
    i = ticks.minimum(last[:, None]).to(q.dtype)
    # Greatest forward-feasible minorant and least backward-feasible majorant.
    # Both are monotonic with slope <= cap. Clip their midpoint to the two
    # endpoint cones so the actual endpoints remain unchanged.
    base = arc - i * cap
    lo = base.cummin(1).values + i * cap
    hi = base.flip(1).cummax(1).values.flip(1) + i * cap
    prog = torch.maximum(torch.minimum((lo + hi) * 0.5, i * cap), total - cap * (last[:, None] - i))
    prog = torch.minimum(prog.clamp_min(0.0), total)
    right = (prog[:, :, None] > arc[:, None, :]).sum(-1).clamp_min(1).minimum(last[:, None])
    left = right - 1
    offset = arc.gather(1, left)
    scale = ((prog - offset) / (arc.gather(1, right) - offset).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    start, target = at(a, left), at(a, right)
    delta = log_shortest(start.transpose(-1, -2) @ target)
    corrected = start @ rotation(delta * scale[..., None, None])
    # Fast identity for all unaffected samples, endpoints and padding.
    changed = (
        enabled[:, None]
        & (step.amax(1, keepdim=True) > RAD_PER_FRAME)
        & (ticks > 0)
        & (ticks < last[:, None])
        & ((prog - arc).abs() > 1.0e-5)
    )
    moved = torch.where(changed[..., None, None, None], corrected, a)
    original = torch.cat([q[:, PREFIX_SAFE - 1 :, :16], moved], 2)
    return torch.cat([q[:, : PREFIX_SAFE - 1], original], 1)


def transport_decoded(y, n):
    """Retain the prefix exactly. Return the same representation to the native decoder."""
    from round4.geometry import matrices

    assert y.shape == (1, 20 + n, 22, 6), tuple(y.shape)
    body = y[:, 20:]
    q = matrices(body)
    moved = bounded(
        q,
        torch.full((1,), n, dtype=torch.long, device=y.device),
        torch.ones(1, dtype=torch.bool, device=y.device),
    )
    changed = (moved != q).any(-1).any(-1)
    six = torch.where(changed[..., None], moved[..., :2].flatten(-2).to(body), body)
    return torch.cat((y[:, :20], six), 1)
