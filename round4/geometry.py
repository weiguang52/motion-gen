"""Lite represents the first two COLUMNS of each parent-local joint rotation."""
import torch
from torch.nn import functional as F

from round1.codec import PARENTS


def matrices(six):
    a, b = six.reshape(*six.shape[:-1], 3, 2).unbind(-1)
    a = F.normalize(a, dim=-1, eps=1.e-5)
    b = F.normalize(b-a*(a*b).sum(-1, keepdim=True), dim=-1, eps=1.e-5)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def feet(x, rest):
    """World y of [L ankle, R ankle, L foot, R foot] in metres, differentiable in FP32."""
    # Compute only the vertical row of each global transform down the two chains.
    s = x[..., 3:3+9*6].reshape(*x.shape[:-1], 9, 6)
    rot = matrices(s)
    y = (x[..., 1]+rest[0, 1]).unsqueeze(-1)
    up = rot[..., 0, 1, :].unsqueeze(-2)
    hip = y+(up*(rest[1:3]-rest[0])).sum(-1)
    out = []
    for i in (1, 4, 7):
        up = (up.unsqueeze(-2) @ rot[..., i:i+2, :, :]).squeeze(-2)
        hip = hip+(up*(rest[i+3:i+5]-rest[i:i+2])).sum(-1)
        if i > 1:
            out.append(hip)
    return torch.cat(out, -1)


def relative(x, rest):
    """No global translation or ground shift. Use FK inside a flow prediction."""
    r = matrices(x[..., 3:135].reshape(*x.shape[:-1], 22, 6))
    pos, glob = [x[..., :3]*0], [r[..., 0, :, :]]
    for j, p in enumerate(PARENTS[1:], 1):
        p = int(p)
        pos.append(pos[p]+(glob[p] @ (rest[j]-rest[p])[:, None]).squeeze(-1))
        glob.append(glob[p] @ r[..., j, :, :])
    return torch.stack(pos, -2).flatten(-2)
