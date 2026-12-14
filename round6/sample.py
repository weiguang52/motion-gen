"""Offline reconstruction of R6 on fresh noise, same protocol and seeds as R5."""
import argparse
import gc

import numpy as np
import torch
from torch.nn.functional import pad

from round1.codec import check
from round3.sample import dup, rng
from round4.baselines import PROTOCOL, datasets, init, record
from round5.sample import Single, prepare
from round5.text import word_features
from .config import output, SEEDS, PARENT, code_id
from .stages import terminal
from .text import instruction, parse
from .train import weights


class Refined(Single):
    def __init__(self, rows, seed, primary=False):
        aliases = [instruction(r["prompt"], 2) for r in rows]
        # Never append supplemental captions to the reference encoder batches.
        # Even padding a batch can change the last few FP32 bits.
        extra = [{"prompt": s} for p in aliases for s in (p.text, p.body)]
        super().__init__(rows if primary else rows + extra, "r5_4k")
        self.head, self.info = weights(seed)
        check(self.delta == PARENT, "non-matching R5")

    def continue_motion(self, rows, past, h, n, emb, ablation):
        check(n in (90, 180) and h == 20 and emb is None and ablation == "none", "not a registered interval")
        b = len(rows)
        history = [past[r["prefix_id"]] for r in rows]
        ori = torch.tensor(np.stack([a["hy"] for a in history]), device="cuda", dtype=torch.float32)
        clean = torch.where(self.keep, (ori-self.mu)/self.scale, 0.)
        seeds = sorted({r["seed"] for r in rows})
        noise = torch.stack([torch.randn(n, self.d, generator=rng(s), device="cuda") for s in seeds])
        x = pad(noise[[seeds.index(r["seed"]) for r in rows]], (0, 0, 0, 340-n))
        valid = torch.arange(360, device="cuda")[None].expand(b, -1) < h+n
        items = [parse(r["prompt"], a["joints"]) for r, a in zip(rows, history)]
        states, kinds, texts, simple, order = zip(*items)
        emb = self.embeddings([{"prompt": p.body} for p in items])
        gesture = self.embeddings([{"prompt": p} for p in texts])[0] if any(order) else emb[0]
        order = torch.tensor(order, device="cuda")
        cache, support = prepare(self.ad, clean, valid, h, torch.tensor(states, device="cuda"),
                                 torch.tensor(kinds, device="cuda"))
        guide = self.ad.articulation.guide(
            gesture[b:], torch.as_tensor(np.stack([word_features(p) for p in texts]), device="cuda"),
            torch.tensor(simple, device="cuda"), torch.arange(340, device="cuda")[None],
            x, self.mu, self.scale, self.keep)
        valid2 = dup(valid)
        with self.ad.enabled(*support):
            for i in range(16):
                level = self.grid[i]
                z = dup(torch.cat((clean, x), 1))
                u, v = self.b.predict(z, level.expand(2*b), valid2, emb)[:, h:].float().chunk(2)
                raw = u+self.opt["cfg"]*(v-u)
                pred, _ = self.ad.velocity(raw, x, level.expand(b), cache, self.mu, self.scale,
                                           self.keep, self.rest, guide=guide, reconcile=True)
                if i == 15:
                    pred = terminal(self.head, x, pred, clean, valid, cache, guide, order,
                                    self.mu, self.scale, self.keep)
                x = x+(self.grid[i+1]-level)*pred
        result = x[:, :n]*self.std+self.mu
        check(torch.isfinite(result).all().item(), "nonfinite output")
        return torch.cat((ori, result), dim=1)


def recipe():
    return code_id("sample", "checks", "text", "stages", "reach", "graph", "entry")


@torch.no_grad()
def sample_groups(seed, rows, groups, past, primary):
    runner = Refined(rows, seed, primary)
    meta = dict(manifest=PROTOCOL, batch=10, adapter=runner.delta, checkpoint=runner.b.checkpoint,
                source=recipe(), precision="fp32", mode=runner.opt, seed=seed, model_calls=16,
                head=runner.info["sha256"])
    try:
        for tag, batch in groups.items():
            record(output()/str(seed)/"predictions", tag, batch, past, {"result": runner.draw}, meta)
    finally:
        runner.ad.remove()


@torch.no_grad()
def run(seed):
    from .checks import supplemental
    init()
    sets, past = datasets()
    extras, held = supplemental()
    past.update(held)
    sample_groups(seed, sets["primary"], sets, past, True)
    gc.collect()
    torch.cuda.empty_cache()
    sample_groups(seed, extras["extra"] + extras["crossover"], extras, past, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    run(p.parse_args().seed)
