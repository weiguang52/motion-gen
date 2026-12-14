"""All inputs to generation are prompt, prefix, duration and noise. No scoring labels."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import pad

from round1.adapter import GROUPS
from round1.backends import Backend
from round1.codec import check, sha256
from round3.control import condition
from round3.intent import route, policy_index, EXPRESS
from round3.protocol import DATA as DATASET, HYPER, PACK, load_json
from round3.sample import Runner, dup, rng
from round3.train import restore, nulls
from .baselines import OUT, PROTOCOL, datasets, init, record
from .batch import DATA
from .control import Lite
from .rules import TRIAL, REPEAT
from .train import ROOT, code_id

RUNS = {"pilot": (TRIAL, 2000), "extend": (TRIAL, 10000), "repeat": (REPEAT, 10000)}


def trained(mode):
    seed, steps = RUNS[mode]
    folder = ROOT/(mode+"-"+str(seed))
    path = folder/f"adapter_{steps:04d}.npz"
    manifest = load_json(folder/"verified.json")
    check(manifest["data"] == DATA and manifest["updates"] == steps and manifest["seed"] == seed
          and manifest["checkpoints"][str(steps)] == sha256(path) and manifest["reload_exact"]
          and manifest["protocol"] == PROTOCOL and manifest["code"] == code_id(), "unverified model")
    return path, manifest


def state_and_route(prompt, joints):
    j = joints[-1]
    hip = j[0, 1]
    dh = hip-j[[7, 8, 10, 11], 1].min()
    seated = bool(dh < .275 and j[15, 1]-hip > .265 and j[[4, 5], 1].min()-hip > -.18)
    return (2 if seated else int(dh > .65)), route(prompt, seated=seated)


class Supported(Runner):
    def __init__(self, rows, mode):
        path, manifest = trained(mode)
        self.arm = "hy"
        self.opt = HYPER["hy"]
        self.delta = sha256(path)
        self.prompts = list(dict.fromkeys(r["prompt"] for r in rows))
        config = SimpleNamespace(arm="hy", dataset=DATASET, weights=Path(os.environ["HYC"]))
        self.b = Backend(config, [{"text": p} for p in self.prompts])
        self.ad = Lite(self.b.model).cuda().eval()
        restore(path, self.ad)
        files = [self.b.stats/f for f in ("Mean.npy", "Std.npy")]
        check(self.b.checkpoint == manifest["checkpoint"] and self.b.config_sha == manifest["config"]
              and [sha256(p) for p in files] == manifest["stats"], "parent changed")
        self.mu, self.std = [torch.as_tensor(np.load(p, allow_pickle=False).reshape(-1),
                             device="cuda", dtype=torch.float32) for p in files]
        self.d = len(self.std)
        self.keep = self.std >= .001
        self.std = torch.where(self.keep, self.std, 0.)
        self.scale = torch.where(self.keep, self.std, 1.)
        self.null = nulls(self.b)
        self.grid = torch.linspace(0, 1, self.opt["steps"]+1, device="cuda")
        self.rest = torch.tensor(np.load(PACK/"rest.npy", allow_pickle=False),
                                 device="cuda", dtype=torch.float32)

    def draw(self, rows, past, h, n, *, emb=None, ablation="none"):
        check(ablation in ("none", "ungated", "native", "no_teacher", "no_height", "no_delta"),
              "unsupported ablation")
        if not h or ablation == "native":
            return super().draw(rows, past, h, n, ablation == "ungated", emb, skip=False)
        check(h == 20 and 1 <= n <= 360-h and ablation != "ungated", "invalid prefix request")
        b = len(rows)
        history = [past[r["prefix_id"]] for r in rows]
        ori = torch.tensor(np.stack([a["hy"] for a in history]), device="cuda", dtype=torch.float32)
        clean = torch.where(self.keep, (ori-self.mu)/self.scale, 0.)
        seeds = sorted({r["seed"] for r in rows})
        noise = torch.stack([torch.randn(n, self.d, generator=rng(s), device="cuda") for s in seeds])
        x = pad(noise[[seeds.index(r["seed"]) for r in rows]], (0, 0, 0, 360-h-n))
        valid = torch.arange(360, device="cuda")[None].expand(b, -1) < h+n
        lengths = torch.full((b,), h, dtype=torch.long, device="cuda")
        groups = torch.ones((b, 360, len(GROUPS)), dtype=torch.bool, device="cuda")
        prompts = [state_and_route(r["prompt"], a["joints"]) for r, a in zip(rows, history)]
        state, policy = torch.zeros((2, b, 3), device="cuda")
        for i, (st, kind) in enumerate(prompts):
            state[i, st] = 1.
            policy[i, policy_index(kind)] = 1.
        kinds = torch.tensor([k for _, k in prompts], device="cuda")
        obs = pad(clean, (0, 0, 0, 360-h))
        _, ctx, missing, _ = condition(obs, obs, valid, groups, lengths, state, policy)
        cache = self.ad.reference(ctx, lengths, kinds, state, groups)
        cache = (cache[0], *(a[:, h:] for a in cache[1:]))
        if emb is None:
            emb = self.embeddings(rows)
        active = any(st == 2 and k == EXPRESS for st, k in prompts)
        semantic = active and ablation != "no_teacher"
        full, context, miss = dup(valid), dup(ctx), dup(missing)

        def cfg(z, level, adapt):
            scope = self.ad.enabled(context, miss) if adapt else nullcontext()
            with scope:
                z = dup(torch.cat((clean, z), 1))
                u, v = self.b.predict(z, level.expand(2*b), full, emb)[:, h:].float().chunk(2)
            return u+self.opt["cfg"]*(v-u)

        parallel = x
        for i in range(self.opt["steps"]):
            t = self.grid[i]
            dt = self.grid[i+1]-t
            raw = cfg(x, t, ablation != "no_delta")
            native = cfg(parallel, t, False) if semantic else raw
            pred, _ = self.ad.field(raw, x, t.expand(b), cache, native, self.mu, self.scale,
                                    self.keep, self.rest, teacher_state=parallel if semantic else None,
                                    use_semantics=semantic, height=ablation != "no_height", reconcile=active)
            x = x+dt*pred
            if semantic:
                parallel = parallel+dt*native
        result = x[:, :n]*self.std+self.mu
        check(torch.isfinite(result).all().item(), "nonfinite generation")
        return torch.cat((ori, result), dim=1)


@torch.no_grad()
def run(mode):
    sets, past = datasets()
    for tags in (("primary", "swap"), ("explicit",)):
        init()
        runner = Supported(sets["primary"]+(sets["explicit"] if len(tags) == 1 else []), mode)
        meta = dict(manifest=PROTOCOL, batch=10, adapter=runner.delta, checkpoint=runner.b.checkpoint,
                    source=sha256(Path(__file__)), precision="fp32", mode=runner.opt)
        for tag in tags:
            record(OUT/"predictions"/mode, tag, sets[tag], past, {"result": runner.draw}, meta)
        runner.ad.remove()
        del runner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=RUNS)
    run(p.parse_args().mode)
