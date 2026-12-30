"""Generic whole-window sampling at recorded speed, independent of predicted motion."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256
from round5.text import word_features
from round7.natural import embedding
from round8.field import Evidence
from .bank import verified, root


def window(size, core, budget, u):
    """Fit all of the annotation when it fits, else sample wholly inside it.

    Use real context at both ends when possible. Never tile a short take.
    """
    a, b = core
    check(0 <= a < b <= size and 0 <= u < 1 and 1 <= budget <= 180, "bad sampling bounds")
    length = min(size, budget)
    i, j = sorted((a, b-length))
    lo, hi = max(0, i), min(size-length, j)
    return lo+int(u*(hi-lo+1)), length


# Distinct sources per batch. Scarce head classes primarily use old replay.
COUNTS = {"wave_l": 6, "wave_r": 6, "point_l": 4, "point_r": 4, "clap": 5, "salute_r": 2,
          "arms": 4, "nod": 4, "open": 4, "shake": 4, "shrug": 4, "context": 2, "diverse": 5}


class Draw:
    def __init__(self, rows, seed):
        self.rows = rows
        self.rand = np.random.default_rng(seed)
        self.pools = {}
        for i, r in enumerate(rows):
            k = r["key"] or ("diverse" if r["origin"] == "diverse" else "context")
            self.pools.setdefault(k, []).append(i)
        check(set(self.pools) == set(COUNTS), "incomplete coverage")
        self.rates = {}
        for k, ids in self.pools.items():
            cnt = Counter(rows[i]["actor"] for i in ids)
            self.rates[k] = np.array([cnt[rows[i]["actor"]]**.5 for i in ids])

    def select(self):
        # Weighted without replacement. Share actor and take exclusion across
        # left and right views. Every weaker-supported class has replay data.
        actors, groups = set(), set()
        order = list(COUNTS)
        if self.rand.random() < .5:
            order.reverse()
        chosen = []
        for k in order:
            draw = self.rand.exponential(scale=self.rates[k])
            missing = COUNTS[k]
            for j in draw.argsort():
                i = self.pools[k][j]
                r = self.rows[i]
                key = (k.split("_")[0], r["actor"])
                if r["group"] in groups or key in actors:
                    continue
                actors.add(key)
                groups.add(r["group"])
                chosen.append(i)
                missing -= 1
                if not missing:
                    break
            check(missing == 0, "too few independent sources")
        u = self.rand.random(len(chosen))
        budgets = self.rand.choice((75, 90, 105, 120, 150, 180, 180, 180), len(chosen))
        return [(i, *window(self.rows[i]["frames"], self.rows[i]["core"], int(n), v))
                for i, v, n in zip(chosen, u, budgets)]


class Corpus:
    def __init__(self, net, seed):
        rows, phrases, lang, meta = verified()
        self.info = [v[0] for v in rows]
        self.draw = Draw(self.info, seed)
        dev = net.keys.device
        self.evidence = Evidence().to(dev).eval()
        self.text = torch.as_tensor(lang, dtype=torch.float32, device=dev)
        self.lexical = torch.as_tensor(np.stack([word_features(t) for t in phrases]), device=dev)
        self.coverage = torch.as_tensor(np.stack([self.evidence.lexicon(t) for t in phrases]), device=dev)
        check(torch.allclose(embedding(self.text, self.lexical), net.keys, atol=1.e-6),
              "incompatible R8 vocabulary")
        index = {p: i for i, p in enumerate(phrases)}
        self.lookup = torch.tensor([[index[t] for t in r["forms"]] for r in self.info], device=dev)
        self.mask = torch.as_tensor(np.stack([m for r, x, m in rows]), device=dev).bool()
        x = np.zeros((len(rows), 300, 60), np.float32)
        for i, (_, v, _) in enumerate(rows):
            x[i, :len(v)] = v
        stats = [Path("stats")/p for p in ("Mean.npy", "Std.npy")]
        check([sha256(p) for p in stats] == meta["stats"], "normalization")
        mu, std = [torch.tensor(np.load(p, allow_pickle=False).reshape(-1)[75:135],
                               dtype=torch.float32, device=dev) for p in stats]
        self.live = std >= .001
        self.data = (torch.tensor(x, device=dev)-mu)/std.clamp_min(.001)
        self.summary = dict(bank=sha256(root()/"bank.json"), text=self.evidence.identity,
                            normalized=meta["stats"], batch=COUNTS, views=len(rows))

    def batch(self, gen):
        draw = self.draw.select()
        dev = self.data.device
        ids, offsets, lengths = torch.tensor(draw, device=dev).T
        prompt = self.lookup[ids, torch.randint(0, 2, ids.shape, generator=gen, device=dev)]
        ti = torch.arange(180, device=dev)[None]
        ok = ti < lengths[:, None]
        active = self.mask[ids, None].repeat_interleave(6, -1) & self.live & ok[..., None]
        clean = torch.where(active, self.data[ids[:, None], (offsets[:, None]+ti).clamp_max(299)], 0.)
        z = torch.randn(clean.shape, generator=gen, device=dev)
        t = torch.rand(ids.shape, generator=gen, device=dev)
        return (clean, z, t, prompt, lengths, ok, active), draw
