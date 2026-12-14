"""Fine-tune only the R8 local velocity field, one supervised flow-matching objective."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import init
from round6.train import snapshot
from round7.learn import restore, SEEDS
from round8.episode import weights as previous
from .data import root, recipe as inputs
from .windows import Corpus, COUNTS

SAVES = (240, 640, 1200, 1600)
STEPS = max(SAVES)
LR = 5.e-5


def recipe():
    return dict(inputs(), **{k: sha256(Path(__file__).with_name(k+".py"))
                            for k in ("bank", "windows", "train")})


def masked_mse(velocity, clean, noise, active):
    error = torch.where(active, velocity-(clean-noise), 0.)
    return (error.square().sum((1, 2))/active.sum((1, 2)).clamp_min(1)).mean()


def loss(net, data, batch):
    clean, z, t, prompt, lengths, ok, active = batch
    ctx, parts, trust = data.evidence(net, data.text[prompt], data.lexical[prompt], data.coverage[prompt])
    # Match the existing R8 single Gaussian draw. Only the DC component
    # depends on the length. Never score, roll out, or resample a proposal.
    dc = (z*ok[..., None]).sum(1)/lengths[:, None]
    amp = .65*((180-lengths)/90.).clamp(0., 1.)
    noise = z-(dc*amp[:, None]*(parts*trust).repeat_interleave(6, -1))[:, None]
    state = torch.lerp(noise, clean, t[:, None, None])
    velocity = net(state, t, ctx, parts, ok)
    return masked_mse(velocity, clean, noise, active)


def weights(seed, device, stage):
    check(seed in SEEDS and stage in {f"s{k}" for k in SAVES}, "unknown checkpoint")
    _, parent = previous(seed, "cpu")
    d = root()/"train"/str(seed)
    r = load_json(d/"verified.json")
    file = d/(stage+".npz")
    check(r["code"] == recipe() and r["start"] == parent["sha256"] and
          r["seed"] == seed and r["steps"] == STEPS and r["log"] == sha256(d/"updates.jsonl")
          and r["files"][stage] == sha256(file) and r["replayed"] and
          r["corpus"]["bank"] == sha256(root()/"bank.json"), "training identity")
    return restore(file, device), dict(r, sha256=r["files"][stage], selection=stage)


def train(seed, run):
    init()
    net, parent = previous(seed)
    data = Corpus(net, seed+10000)
    net.train()
    batch_size = sum(COUNTS.values())
    path = root()/"train"
    path.mkdir(exist_ok=True)
    d = path/str(seed)
    guard = path/f"load_{seed}.json"
    spec = dict(seed=seed, lr=LR, code=recipe(), start=parent["sha256"], parent="R8/episode",
                steps=STEPS, batch=batch_size, corpus=data.summary, saves=list(SAVES),
                objective="observed_velocity_mse", fps=30, precision="fp32")
    check(not d.exists(), "refuse to overwrite training")
    if run:
        check(load_json(guard) == spec, "preflight mismatch")
        d.mkdir()
        write(d/"settings.json", spec)
    gen = torch.Generator(device="cuda").manual_seed(seed+10001)
    optim = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01, fused=True)
    before = {k: p.detach().clone() for k, p in net.named_parameters()}
    seen, counts, frames = Counter(), Counter(), Counter()
    start = time.monotonic()
    files = {}
    log = open(d/"updates.jsonl", "x") if run else None
    try:
        for i in range(1, (STEPS if run else 3)+1):
            batch, draw = data.batch(gen)
            for j, _, n in draw:
                r = data.info[j]
                seen[r["index"]] += 1
                label = r["origin"]+"/"+str(r["key"])
                counts[label] += 1
                frames[label] += n
            optim.zero_grad(set_to_none=True)
            flow = loss(net, data, batch)
            flow.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            eta = LR*min(i/40., 1.)*(.2+.4*(1.+math.cos(i*math.pi/STEPS)))
            optim.param_groups[0]["lr"] = eta
            optim.step()
            v = torch.stack((flow, norm)).detach().cpu().tolist()
            check(np.isfinite(v).all() and min(v) > 0., "invalid update")
            if log:
                log.write(json.dumps(dict(step=i, loss=v[0], grad=v[1], lr=eta, draw=draw),
                                     allow_nan=False)+"\n")
            if i % 100 == 0 or i <= 3:
                print("FLOW", seed, i, [round(j, 5) for j in v], round(time.monotonic()-start, 2), flush=True)
                if log:
                    log.flush()
            if i in SAVES:
                stage = f"s{i}"
                f = d/(stage+".npz")
                files[stage] = snapshot(f, net)
                clone = restore(f, "cuda")
                with torch.no_grad():
                    check(all(torch.equal(x, clone.state_dict()[k]) for k, x in net.state_dict().items())
                          and torch.equal(loss(net.eval(), data, batch), loss(clone, data, batch)),
                          "reload drift")
                net.train()
    finally:
        if log:
            log.close()
    check(all(torch.isfinite(p).all() and not torch.equal(p, before[k])
              for k, p in net.named_parameters()), "no measurable update")
    if not run:
        write(guard, spec)
        print("LOAD_OK", seed, flush=True)
        return
    check(sum(counts.values()) == STEPS*batch_size and
          all(r["index"] in seen for r in data.info if r["origin"] not in ("diverse", "paired")),
          "training coverage")
    write(d/"verified.json", dict(**spec, files=files, log=sha256(d/"updates.jsonl"),
          draws=counts, frames=frames, observed=len(seen), replayed=True,
          seconds=time.monotonic()-start))
    print("VERIFIED", seed, files, len(seen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", choices=SEEDS, type=int, required=True)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    train(a.seed, a.run)
