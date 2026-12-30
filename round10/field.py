"""Local arm velocity with a frozen R8 path and a trainable full-window residual.

The network sees noisy pose, text, observed joints, diffusion time and the
padding mask. It has no action id, motion database, clock or rollout target.
"""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from round1.codec import check, sha256
from round7.natural import Block
from .windows import Corpus
from .train import recipe as initial


class WindowField(nn.Module):
    """Preserve the clean prior, add one velocity in its native coordinates."""
    def __init__(self, parent, width=128):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.condition = nn.Sequential(nn.Linear(140, width), nn.SiLU(), nn.Linear(width, width))
        self.embed = nn.Linear(121, width)
        self.context = nn.Linear(width, width)
        self.blocks = nn.ModuleList(Block(width, d) for d in (1, 2, 4, 8, 4, 2, 1))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 60))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        # Data-authorized joints only. Never learn a head, leg or root correction.
        self.register_buffer("arm", torch.tensor([0., 1., 1., 0., 1., 1., 1., 1., 1., 1.]))

    @property
    def keys(self):
        return self.parent.keys

    @property
    def parts(self):
        return self.parent.parts

    @property
    def language(self):
        return self.parent.language

    def forward(self, x, t, ctx, parts, valid):
        v = self.parent(x, t, ctx, parts, valid)
        weight = (parts*self.arm).repeat_interleave(6, -1)[:, None]
        live = valid[..., None].to(x.dtype)
        level = t[:, None]
        # Use the very same state's predicted endpoint as a feature, not
        # an independently drawn plan. Both paths are evaluated at the same t.
        y = x+(1.-level[:, :, None])*v
        u = self.embed(torch.cat([x*weight, y*weight, live], -1))*live
        c = self.condition(torch.cat([ctx, parts, 3.*level, 3.*(1.-level)], -1))
        c = c+self.context(u.sum(1)/live.sum(1).clamp_min(1.))
        # A shared temporal convolution over the full window. Three-frame
        # pooling is internal only; no resampling of targets or exported motion.
        u = F.avg_pool1d(u.transpose(1, 2), 3, 3).transpose(1, 2)
        keep = F.max_pool1d(live.transpose(1, 2), 3, 3).transpose(1, 2)
        for block in self.blocks:
            u = block(u, c, keep)
        change = self.out(u)*keep
        delta = F.interpolate(change.transpose(1, 2), scale_factor=3., mode="linear",
                              align_corners=False).transpose(1, 2)
        return v+delta*live*weight


COUNTS = {"wave_l": 6, "wave_r": 6, "point_l": 4, "point_r": 4, "clap": 6, "salute_r": 3,
          "arms": 4, "open": 4, "shrug": 3, "context": 4}


class Observations(Corpus):
    """No generated supervision. Keep archived replay for the real non-target tasks."""
    def __init__(self, net, seed):
        super().__init__(net, seed)
        valid = []
        m = self.mask & net.arm.bool()
        for i, (row, ok) in enumerate(zip(self.info, m.any(dim=1).tolist(), strict=True)):
            if row["origin"] not in ("paired", "diverse") and ok:
                valid.append(i)
        self.mask = m
        self.retained = valid
        self.draw = ObservedDraw(self.info, seed, valid)
        self.summary.update(batch=COUNTS, source_count=len({self.info[i]["id"] for i in valid}))


class ObservedDraw:
    def __init__(self, rows, seed, retained):
        import numpy as np
        from collections import Counter
        self.rand = np.random.default_rng(seed)
        self.rows = rows
        self.pools = {k: [] for k in COUNTS}
        for i in retained:
            self.pools[rows[i]["key"] or "context"].append(i)
        self.rates = {}
        for k, idx in self.pools.items():
            cnt = Counter(rows[j]["actor"] for j in idx)
            check(len(cnt) >= COUNTS[k], "insufficient actor diversity")
            self.rates[k] = np.asarray([cnt[rows[j]["actor"]]**.5 for j in idx])

    def select(self):
        from .windows import window
        # Same whole-window draw as the ablation restricted to known real arms.
        actors, seen, picked = set(), set(), []
        order = list(COUNTS)
        if self.rand.random() < .5:
            order.reverse()
        for k in order:
            costs = self.rand.exponential(scale=self.rates[k])
            left = COUNTS[k]
            for i in costs.argsort():
                j = self.pools[k][i]
                row = self.rows[j]
                owner = (k.split("_")[0], row["actor"])
                if row["group"] in seen or owner in actors:
                    continue
                actors.add(owner)
                seen.add(row["group"])
                picked.append(j)
                left -= 1
                if not left:
                    break
            check(not left, "source quota")
        start = self.rand.random(len(picked))
        lengths = self.rand.choice((75, 90, 105, 120, 150, 180, 180, 180), len(picked))
        return [(j, *window(self.rows[j]["frames"], self.rows[j]["core"], int(n), u))
                for j, n, u in zip(picked, lengths, start)]


def recipe():
    return dict(initial(), **{k: sha256(Path(__file__).with_name(k+".py")) for k in ("field", "adapt")})
