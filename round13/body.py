"""Batched FK and the exact vertical display-surface constraints in the final flow."""
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from round1.codec import PARENTS, check, sha256
from round6.plane import SOURCE


def tables():
    root = Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"

    def read(key, n, dtype=np.float32):
        f = root/(key+".bin")
        check(sha256(f) == SOURCE[key], "wrong display asset")
        return np.fromfile(f, dtype=dtype).reshape(-1, n)

    j = read("j_template", 3)[:22]
    v = read("v_template", 3)
    skin = read("skinIndice", 4, np.uint16)
    mass = read("skinWeights", 4)
    check(len(v)==24256 and np.abs(mass.sum(1)-1).max() < 3.e-6, "skin partition")
    # Fingers are neutral in this 22-joint export. Their rigid transforms
    # reduce to the corresponding wrist. No change to the template mesh.
    owner = np.where(skin < 22, skin, np.where(skin < 37, 20, 21))
    main = owner[np.arange(len(v)), mass.argmax(1)]
    seat = (main <= 2) & (np.linalg.norm(v-j[0], axis=1) <= .20)
    regions = [np.isin(main, [7, 10]), np.isin(main, [8, 11]), seat, main==20, main==21]
    other = ~np.logical_or.reduce(regions)
    groups = regions[:3]+[other]+regions[3:]
    check(np.all(np.stack(groups).sum(0)==1), "surface coverage")
    path = np.zeros((22, 22, 3), np.float64)
    for child, parent in enumerate(PARENTS[1:], 1):
        path[child] = path[parent]
        path[child, parent] = j[child]-j[parent]
    # For each v, sum_j Rworld_j @ lever[j,v] is its pelvis-relative
    # position, including the offset of each skinning joint itself.
    lever = np.zeros((len(v), 22, 3), np.float64)
    for index, weight in zip(owner.T, mass.T):
        lever += weight[:, None, None]*path[index]
        lever[np.arange(len(v)), index] += weight[:, None]*(v-j[index])
    lengths = tuple(int(r.sum()) for r in groups)
    check(lengths[:2]==(1446, 1446) and lengths[-2:]==(2299, 2299), "wrong regions")
    arr = np.concatenate([lever[m] for m in groups], 0)
    return j, path.reshape(22, 66).T, arr.reshape(len(v), 66).T, lengths


def topology():
    # Doubling on the parent tree. Use identity slot 22 for ancestors above root.
    p = np.array([22, *PARENTS[1:]], dtype=np.int64)
    links = []
    while np.any(p!=22):
        links.append(p)
        p = np.r_[p, 22][p]
    return links


def mv(a, b):
    return (a@b.unsqueeze(-1)).squeeze(-1)


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        j, path, surface, self.widths = tables()
        for name, value in (("rest", j), ("path", path), ("surface", surface)):
            self.register_buffer(name, torch.tensor(value.copy(), dtype=torch.float32).contiguous(),
                                 persistent=False)
        self.register_buffer("eye", torch.eye(3), persistent=False)
        self.register_buffer("links", torch.tensor(np.stack(topology()), dtype=torch.long), persistent=False)

    def world(self, q):
        r = q
        identity = self.eye.expand_as(q[..., :1, :, :])
        for p in self.links.unbind(0):
            r = torch.cat((r, identity), -3).index_select(-3, p)@r
        return r

    def relative(self, r):
        a = r.transpose(-3, -2).flatten(-2)
        return (a@self.path).transpose(-2, -1)

    def low(self, r):
        # Exact per-region minimum, not a proxy at the joint centres.
        a = r[..., 1, :].flatten(-2)
        h = a@self.surface
        return torch.stack([part.amin(-1) for part in h.split(self.widths, -1)], -1)
