"""A separate, paired sampler trial. Do not modify the original lock or its responses."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad
from round1.codec import check, sha256
from round3.sample import dup, rng
from round4.baselines import datasets, init, record
from round5.sample import count_steps
from round7.field import parse
from .data import root
from .sample import Single as Baseline


def identity():
    names = ("center", "center_entry", "center_service", "center_graph")
    return {k:sha256(Path(__file__).with_name(k + ".py")) for k in names}


def attenuate(x, n, confidence):
    """Shrink only the DC component of the observed local prior, once before sampling.

    No change to time-varying noise, unobserved parts, padding or the support.
    There is one Gaussian draw; no scoring, sorting or resampling at inference.
    """
    check(x.ndim == 3 and x.shape[2] == 201 and 20 <= n <= min(180, x.shape[1])
          and confidence.shape == (x.shape[0], 60), "invalid local prior")
    if n == 180:
        return x
    a = .65 * min(1., (180 - n) / 90.)
    local = x[:, :n, 75:135]
    y = x.clone()
    y[:, :n, 75:135] = local - local.mean(1, keepdim=True) * (confidence[:, None] * a)
    return y


class Single(Baseline):
    def __init__(self, rows, seed, stage=None):
        super().__init__(rows, seed, stage)
        self.meta["innovation"] = identity()

    def draw(self, rows, past, h, n, strength=1.):
        if not h:
            return super().draw(rows,past,h,n,strength)
        b = len(rows)
        with count_steps(self.b.model,b):
            check(h==20 and 20<=n<=180,"unsupported research length")
            history = [past[r["prefix_id"]] for r in rows]
            ori = torch.as_tensor(np.stack([a["hy"] for a in history]),device="cuda",dtype=torch.float32)
            clean = torch.where(self.keep,(ori-self.mu)/self.scale,0.)
            noise = torch.stack([torch.randn(n,self.d,generator=rng(r["seed"]),device="cuda") for r in rows])
            x = pad(noise,(0,0,0,340-n))
            valid = torch.arange(360,device="cuda")[None].expand(b,-1)<h+n
            plans = [parse(r["prompt"],a["joints"]) for r,a in zip(rows,history)]
            emb = self.embeddings([{"prompt":p.text} for p in plans])
            aux, ctx = self.ad.conditions(clean,valid,plans,emb[0][b:],strength)
            self.coverage = aux[8].unflatten(-1,(10,6))[...,0]
            x = attenuate(x,n,aux[8])
            valid2 = dup(valid)
            with self.ad.enabled(*ctx):
                for i in range(16):
                    t = self.grid[i]
                    z = dup(torch.cat((clean,x),1))
                    u,v = self.b.predict(z,t.expand(2*b),valid2,emb)[:,h:].float().chunk(2)
                    raw = u+5.*(v-u)
                    p = self.ad.velocity(raw,x,t.expand(b),aux,self.mu,self.scale,self.keep,self.rest)
                    if i==15:
                        p = self.ad.terminal(x,p,aux,self.mu,self.scale,self.keep)
                    x = x+p/16.
            y = x[:,:n]*self.std+self.mu
            check(torch.isfinite(y).all(),"nonfinite proposal")
            return torch.cat((ori,y),1)


@torch.no_grad()
def main(seed,trial):
    check(trial.isidentifier(),"invalid raw folder")
    out=root()/str(seed)/trial
    check(not out.exists(),"new raw output required")
    init()
    sets,past=datasets()
    engine=Single(sets["primary"],seed)
    try:
        for tag in ("primary","swap"):
            record(out,tag,sets[tag],past,{"result":engine.draw},engine.meta)
    finally:
        engine.ad.remove()
