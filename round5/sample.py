"""FP32, 16 Euler steps. One CFG batch per step, including when the gesture guide is active."""
from contextlib import contextmanager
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
from round3.protocol import DATA as DATASET, HYPER, PACK, load_json
from round3.sample import Runner, dup, rng
from round3.train import restore, nulls
from round4.baselines import PROTOCOL, datasets, init, record
from round4.sample import state_and_route
from .batch import DATA, AUDIT, LABELS
from .clean import project
from .student import Student
from .text import plan_text, word_features
from .train import SEED, code_id, MILESTONES

STEPS = {"r5_2k": 2000, "r5_4k": 4000}


def verified(mode):
    steps = STEPS[mode]
    folder = project()/"train"
    path = folder/f"adapter_{steps:04d}.npz"
    meta = load_json(folder/"verified.json")
    probe = load_json(folder/f"probe_{steps:04d}.json")
    check(meta["data"] == DATA and meta["audit"] == AUDIT and meta["labels"] == LABELS
          and meta["updates"] == MILESTONES[-1] and meta["seed"] == SEED
          and meta["checkpoints"][str(steps)] == sha256(path) == probe["delta"]
          and meta["reload_exact"] and meta["protocol"] == PROTOCOL and meta["code"] == code_id(),
          "unverified single-pass student")
    return path, meta


def parse(text, observed):
    state, _ = state_and_route(text, observed)
    kind, motion, simple = plan_text(text, state == 2)
    return state, kind, motion, simple


def prepare(ad, clean, valid, h, states, kinds):
    b, width = valid.shape
    length = torch.full((b,), h, dtype=torch.long, device=clean.device)
    groups = torch.ones((b, width, len(GROUPS)), dtype=torch.bool, device=clean.device)
    observed = pad(clean, (0, 0, 0, width-h))
    state = (torch.arange(3, device=clean.device) == states[:, None]).float()
    policy = (torch.arange(3, device=clean.device) == (kinds-(kinds >= 2).long())[:, None]).float()
    _, ctx, missing, _ = condition(observed, observed, valid, groups, length, state, policy)
    cache = ad.reference(ctx, length, kinds, state, groups)
    return (cache[0], *(a[:, h:] for a in cache[1:])), (dup(ctx), dup(missing))


@contextmanager
def count_steps(model, batch):
    calls = []

    def note(module, args, kwargs):
        calls.append(tuple(kwargs["x"].shape))

    handle = model.register_forward_pre_hook(note, with_kwargs=True)
    try:
        yield
        check(calls == [(2*batch, 360, 201)]*16, "not a single CFG pair per Euler level")
    finally:
        handle.remove()


class Single(Runner):
    def __init__(self, rows, mode):
        path, manifest = verified(mode)
        self.arm = "hy"
        self.opt = HYPER["hy"]
        self.delta = sha256(path)
        self.prompts = list(dict.fromkeys(r["prompt"] for r in rows))
        for req in rows:
            entry = plan_text(req["prompt"], True)[1]
            if entry not in self.prompts:
                self.prompts.append(entry)
        config = SimpleNamespace(arm="hy", dataset=DATASET, weights=Path(os.environ["HYC"]))
        self.b = Backend(config, [{"text": p} for p in self.prompts])
        self.ad = Student(self.b.model).cuda().eval()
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
        check(ablation in ("none", "native", "no_phase", "keep_posture"), "invalid probe")
        check(h in (0, 20) and 1 <= n <= 360-h, "invalid request size")
        with count_steps(self.b.model, len(rows)):
            if not h or ablation == "native":
                return super().draw(rows, past, h, n, False, emb, skip=False)
            return self.continue_motion(rows, past, h, n, emb, ablation)

    def continue_motion(self, rows, past, h, n, emb, ablation):
        # Request labels, case IDs, groups and desired results are deliberately unused.
        b = len(rows)
        history = [past[r["prefix_id"]] for r in rows]
        ori = torch.tensor(np.stack([a["hy"] for a in history]), device="cuda", dtype=torch.float32)
        clean = torch.where(self.keep, (ori-self.mu)/self.scale, 0.)
        seeds = sorted({r["seed"] for r in rows})
        noise = torch.stack([torch.randn(n, self.d, generator=rng(s), device="cuda") for s in seeds])
        x = pad(noise[[seeds.index(r["seed"]) for r in rows]], (0, 0, 0, 360-h-n))
        valid = torch.arange(360, device="cuda")[None].expand(b, -1) < h+n
        items = [parse(r["prompt"], a["joints"]) for r, a in zip(rows, history)]
        states, kinds, texts, simple = zip(*items)
        if ablation == "keep_posture":
            texts = [r["prompt"] for r in rows]
        if emb is None:
            emb = self.embeddings([{"prompt": p} for p in texts])
        cache, support = prepare(self.ad, clean, valid, h, torch.tensor(states, device="cuda"),
                                 torch.tensor(kinds, device="cuda"))
        guide = None
        if ablation != "no_phase":
            guide = self.ad.articulation.guide(
                emb[0][b:], torch.as_tensor(np.stack([word_features(p) for p in texts]), device="cuda"),
                torch.tensor(simple, device="cuda"), torch.arange(360-h, device="cuda")[None],
                x, self.mu, self.scale, self.keep)
        valid2 = dup(valid)
        with self.ad.enabled(*support):
            for i in range(self.opt["steps"]):
                level = self.grid[i]
                z = dup(torch.cat((clean, x), 1))
                u, v = self.b.predict(z, level.expand(2*b), valid2, emb)[:, h:].float().chunk(2)
                raw = u+self.opt["cfg"]*(v-u)
                pred, _ = self.ad.velocity(raw, x, level.expand(b), cache, self.mu, self.scale,
                                           self.keep, self.rest, guide=guide, reconcile=True)
                x = x+(self.grid[i+1]-level)*pred
        result = x[:, :n]*self.std+self.mu
        check(torch.isfinite(result).all().item(), "nonfinite generation")
        return torch.cat((ori, result), dim=1)


@torch.no_grad()
def run(mode):
    init()
    sets, past = datasets()
    runner = Single(sets["primary"], mode)
    meta = dict(manifest=PROTOCOL, batch=10, adapter=runner.delta, checkpoint=runner.b.checkpoint,
                source=sha256(Path(__file__)), precision="fp32", mode=runner.opt,
                variant=mode, ablation="none", model_calls=16)
    try:
        for tag in ("primary", "swap", "explicit"):
            record(project()/"predictions"/mode, tag, sets[tag], past, {"result": runner.draw}, meta)
    finally:
        runner.ad.remove()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=STEPS)
    run(p.parse_args().mode)
