"""Differentiable vertical FK in both rigs. Coordinates are Y-up, metres, 30 Hz."""
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn

from round1.codec import check, sha256, PARENTS
from round4.geometry import matrices
from round5.rig import STUDY, WOOD

SOURCE = {
    "j_template": WOOD,
    "skinIndice": "846794fb90ea01e069435ad242caefb3d5c2f913fef3255c247f48836ddc1bda",
    "skinWeights": "343eac2902627ee6b45b547eb7d9f1526562eca7ba178d1dc71f9e466f307a77",
    "v_template": "b9fbe1f34bfe8a07442d11166e169318022a18da8bc62ce0a9930dfdb3171050",
}


def geometry():
    from round3.protocol import PACK
    root = Path(os.environ["HYROOT"]) / "scripts/gradio/static/assets/dump_wooden"

    def load(key, width=3, dtype=np.float32):
        path = root / (key + ".bin")
        check(sha256(path) == SOURCE[key], "unknown geometry " + key)
        return np.fromfile(path, dtype).reshape(-1, width)

    check(sha256(PACK / "rest.npy") == STUDY, "wrong training rest")
    rest = np.load(PACK / "rest.npy", allow_pickle=False).astype(np.float32)
    j = load("j_template")
    indices, weights = load("skinIndice", 4, np.uint16), load("skinWeights", 4)
    ids = np.take_along_axis(indices, weights.argmax(1, keepdims=True), 1).ravel()
    v = load("v_template")
    check(len(v) == len(ids) == 24256 and len(j) == 52, "wooden topology changed")
    # Extremes of each hand in 50 deterministic directions. Proxies only;
    # the final measurements use the full LBS model with all vertices.
    k = np.arange(50)
    z = (k+.5)/25. - 1.
    r = np.sqrt(1. - z*z)
    phi = k*np.pi*(3.-np.sqrt(5.))
    dirs = np.stack([r*np.cos(phi), r*np.sin(phi), z])
    tips = []
    for side in range(2):
        owned = (ids == 20+side) | ((ids >= 22+15*side) & (ids < 37+15*side))
        offset = v[owned] - j[20+side]
        tips.append(offset[(offset @ dirs).argmin(0)])
    return rest, j[:22], np.stack(tips)


def rot(x):
    return matrices(x[..., 3:135].reshape(*x.shape[:-1], 22, 6))


def expmap(w):
    """Small parent-local update with a defined derivative at zero."""
    a, b, c = w.unbind(-1)
    z = a*0
    skew = torch.stack((z, -c, b, c, z, -a, -b, a, z), -1).unflatten(-1, (3, 3))
    theta = ((w*w).sum(-1, keepdim=True) + 1.e-8).sqrt()[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype)
    return eye + (theta.sin()/theta)*skew + .5*(torch.sin(.5*theta)/(.5*theta)).square()*(skew@skew)


def mv(up, local):
    return (up.unsqueeze(-2) @ local).squeeze(-2)


class Plane(nn.Module):
    """Rebase at fixed pelvis as in the HTTP exporter. No global vertical shift."""
    def __init__(self, rest, display, hand):
        super().__init__()
        for key, x in (("rest", rest), ("bones", np.stack([rest, display], 1) -
                        np.stack([rest, display], 1)[PARENTS]), ("hand", hand)):
            self.register_buffer(key, torch.tensor(x, dtype=torch.float32), persistent=False)

    def arms(self, q, height):
        # World up expressed in each joint's own coordinate system.
        up = q[..., 0, 1, :]
        y = height[..., None] + self.rest[0, 1]
        for k in (3, 6, 9):
            y = y + (up[..., None, :] * self.bones[k]).sum(-1)
            up = mv(up, q[..., k, :, :])
        y, up = y[..., None, :], up[..., None, :]
        points, axes = [], []
        for k in (13, 16, 18, 20):
            y = y + (up[..., None, :] * self.bones[k:k+2]).sum(-1)
            up = mv(up, q[..., k:k+2, :, :])
            points.append(y)
            axes.append(up)
        tip = (up[..., None, :] * self.hand).sum(-1).amin(-1)
        return torch.stack(points, -2), torch.stack(axes, -2), y[..., 1] + tip

    def lower(self, q, height):
        up = q[..., 0, 1, :].unsqueeze(-2)
        y = (height+self.rest[0, 1])[..., None, None]
        points = []
        for k in (1, 4, 7, 10):
            y = y + (up[..., None, :] * self.bones[k:k+2]).sum(-1)
            if k != 10:
                up = mv(up, q[..., k:k+2, :, :])
            points.append(y)
        return torch.stack(points, -2)
