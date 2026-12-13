"""Fit only context features with native flow matching, from a frozen arm stage."""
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
from round7.learn import SEEDS
from .data import root
from .field import COUNTS
from .context import CoreObservations, ContextField, recipe
from .adapt import weights as arms
from .train import loss

SAVES = (240, 720)
STEPS = max(SAVES)
LR = 1.4e-3


def previous(seed, device="cuda"):
    return arms(seed, device, "a1760")


def restore(seed, file, device):
    parent, _ = previous(seed, "cpu")
    net = ContextField(parent)
    with np.load(file, allow_pickle=False) as state:
        check(all(np.array_equal(x.numpy(), state["prior."+k])
                  for k, x in parent.state_dict().items()), "frozen arm drift")
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files}, strict=True)
    return net.eval().to(device)


def weights(seed, device, stage):
    check(seed in SEEDS and stage in {f"c{k}" for k in SAVES}, "unknown checkpoint")
    _, parent = previous(seed, "cpu")
    d = root()/"context"/str(seed)
    r = load_json(d/"verified.json")
    file = d/(stage+".npz")
    check(r["code"] == recipe() and r["start"] == parent["sha256"] and
          r["seed"] == seed and r["steps"] == STEPS and r["log"] == sha256(d/"updates.jsonl")
          and r["files"][stage] == sha256(file) and r["replayed"] and
          r["corpus"]["bank"] == sha256(root()/"bank.json"), "training identity")
    return restore(seed, file, device), dict(r, sha256=r["files"][stage], selection=stage)


def train(seed, run):
    init()
    prior, parent = previous(seed)
    torch.manual_seed(seed)
    net = ContextField(prior).cuda()
    data = CoreObservations(net, seed+12000)
    net.train()
    batch_size = sum(COUNTS.values())
    path = root()/"context"
    path.mkdir(exist_ok=True)
    d = path/str(seed)
    guard = path/f"load_{seed}.json"
    spec = dict(seed=seed, lr=LR, code=recipe(), start=parent["sha256"], parent="arms/a1760",
                steps=STEPS, batch=batch_size, corpus=data.summary, saves=list(SAVES),
                objective="observed_velocity_mse", fps=30, precision="fp32")
    check(not d.exists(), "refuse to overwrite training")
    if run:
        check(load_json(guard) == spec, "preflight mismatch")
        d.mkdir()
        write(d/"settings.json", spec)
    gen = torch.Generator(device="cuda").manual_seed(seed+12001)
    variables = [v for v in net.parameters() if v.requires_grad]
    optim = torch.optim.AdamW(variables, lr=LR, weight_decay=.01, fused=True)
    before = {k: p.detach().clone() for k, p in net.named_parameters() if p.requires_grad}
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
            if i == 1:
                check(torch.equal(flow, loss(prior, data, batch)), "nonzero residual at start")
            flow.backward()
            norm = torch.nn.utils.clip_grad_norm_(variables, 1., error_if_nonfinite=True)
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
                stage = f"c{i}"
                f = d/(stage+".npz")
                files[stage] = snapshot(f, net)
                clone = restore(seed, f, "cuda")
                with torch.no_grad():
                    check(all(torch.equal(x, clone.state_dict()[k]) for k, x in net.state_dict().items())
                          and torch.equal(loss(net.eval(), data, batch), loss(clone, data, batch)),
                          "reload drift")
                net.train()
    finally:
        if log:
            log.close()
    check(all(torch.isfinite(p).all() and not torch.equal(p, before[k])
              for k, p in net.named_parameters() if p.requires_grad), "no measurable update")
    if not run:
        write(guard, spec)
        print("LOAD_OK", seed, flush=True)
        return
    check(sum(counts.values()) == STEPS*batch_size and
          all(data.info[j]["index"] in seen for j in data.retained),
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
