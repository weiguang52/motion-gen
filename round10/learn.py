"""Rebuild the final candidates directly from R8 with the neutral wrist bind verified."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import write, load_json
from round4.baselines import init
from round5.clean import digest
from round6.train import snapshot
from round7.learn import SEEDS
from round8.episode import weights as clean
from .bank import reflect
from .data import root, validate
from .field import WindowField, Observations, COUNTS
from .context import ContextField, CoreObservations, recipe as provenance
from .train import loss

# First fit full takes. Refine the global features on complete active intervals.
# Both use the same state interpolation, mask, target and velocity MSE.
PHASES = {"window": (WindowField, Observations, (1760,), 6.e-4, 11000, 2400, "parent"),
          "core": (ContextField, CoreObservations, (120, 360, 720), 1.4e-3, 12000, 720, "prior")}


def recipe():
    return dict(provenance(), **{k: sha256(Path(__file__).with_name(k+".py"))
                                 for k in ("learn", "axes")})


def corrected(data):
    folder = root()/"wrists"
    lock = load_json(folder/"manifest.json")
    check(lock["source"] == recipe()["axes"] and lock["digest"] == digest(lock["rows"]) and
          lock["parent"] == sha256(root()/"donors/manifest.json"), "unverified wrist bind")
    donor = load_json(root()/"donors/manifest.json")["rows"]
    ids = {r["id"] for r in donor if r.get("db") == "bo"}
    check(ids == {r["id"] for r in lock["rows"]} and len(ids) == 98, "wrong bind correction set")
    active = {r["id"]: r for r in data.info if not r["reflected"]}
    mu, std = [torch.tensor(np.load(Path("stats")/p, allow_pickle=False).reshape(-1)[75:135],
                           dtype=torch.float32, device=data.data.device)
               for p in ("Mean.npy", "Std.npy")]
    fixes = {}
    for r in lock["rows"]:
        f = folder/(r["id"]+".npy")
        check(sha256(f) == r["sha256"] and r["max_err"] < 2.e-5, "bad wrist correction")
        fixes[r["id"]] = np.load(f, allow_pickle=False)
    count = 0
    for i in data.retained:
        h = data.info[i]
        if h["id"] not in fixes:
            continue
        x = fixes[h["id"]]
        n = len(x)
        check(n == h["frames"] == active[h["id"]]["frames"], "wrong clock")
        mask = data.mask[i].cpu().numpy().astype(float)
        if h["reflected"]:
            x = reflect(x, mask)[0]
        validate(x, mask)
        target = (torch.as_tensor(x, device=data.data.device)-mu)/std.clamp_min(.001)
        check(torch.equal(data.data[i, :n, :48], target[:, :48]), "non-wrist change")
        data.data[i, :n] = target
        count += 1
    check(count == 149, "missing mirrored or original views")
    data.summary.update(corrected=sha256(folder/"manifest.json"), corrected_views=count)


def ancestor(seed, phase, device):
    if phase == "window":
        return clean(seed, device)
    return weights(seed, device, "w1760")


def restore(seed, phase, file, device):
    parent, _ = ancestor(seed, phase, "cpu")
    cls, _, _, _, _, _, prefix = PHASES[phase]
    net = cls(parent)
    with np.load(file, allow_pickle=False) as state:
        check(all(np.array_equal(x.numpy(), state[prefix+"."+k])
                  for k, x in parent.state_dict().items()), "frozen ancestor drift")
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files}, strict=True)
    return net.eval().to(device)


def weights(seed, device, stage):
    phase = "window" if stage.startswith("w") else "core"
    saves = PHASES[phase][2]
    check(seed in SEEDS and stage in {phase[0]+str(k) for k in saves}, "unknown checkpoint")
    _, parent = ancestor(seed, phase, "cpu")
    d = root()/phase/str(seed)
    r = load_json(d/"verified.json")
    file = d/(stage+".npz")
    check(r["code"] == recipe() and r["start"] == parent["sha256"] and
          r["seed"] == seed and r["steps"] == max(saves) and r["log"] == sha256(d/"updates.jsonl")
          and r["files"][stage] == sha256(file) and r["replayed"] and
          r["corpus"]["bank"] == sha256(root()/"bank.json") and
          r["corpus"]["corrected"] == sha256(root()/"wrists/manifest.json"), "training identity")
    return restore(seed, phase, file, device), dict(r, sha256=r["files"][stage], selection=stage)


def train(seed, phase, run):
    init()
    cls, dataset, saves, lr, offset, decay_steps, _ = PHASES[phase]
    steps = max(saves)
    prior, parent = ancestor(seed, phase, "cuda")
    torch.manual_seed(seed)
    net = cls(prior).cuda()
    data = dataset(net, seed+offset)
    corrected(data)
    net.train()
    batch_size = sum(COUNTS.values())
    path = root()/phase
    path.mkdir(exist_ok=True)
    d = path/str(seed)
    guard = path/f"load_{seed}.json"
    spec = dict(seed=seed, lr=lr, code=recipe(), start=parent["sha256"], parent="R8/episode" if phase == "window" else "window/w1760",
                steps=steps, batch=batch_size, corpus=data.summary, saves=list(saves),
                objective="observed_velocity_mse", fps=30, precision="fp32")
    check(not d.exists(), "refuse to overwrite training")
    if run:
        check(load_json(guard) == spec, "preflight mismatch")
        d.mkdir()
        write(d/"settings.json", spec)
    gen = torch.Generator(device="cuda").manual_seed(seed+offset+1)
    variables = [v for v in net.parameters() if v.requires_grad]
    optim = torch.optim.AdamW(variables, lr=lr, weight_decay=.01, fused=True)
    before = {k: p.detach().clone() for k, p in net.named_parameters() if p.requires_grad}
    seen, counts, frames = Counter(), Counter(), Counter()
    start = time.monotonic()
    files = {}
    log = open(d/"updates.jsonl", "x") if run else None
    try:
        for i in range(1, (steps if run else 3)+1):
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
            eta = lr*min(i/40., 1.)*(.2+.4*(1.+math.cos(i*math.pi/decay_steps)))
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
            if i in saves:
                stage = phase[0]+str(i)
                f = d/(stage+".npz")
                files[stage] = snapshot(f, net)
                clone = restore(seed, phase, f, "cuda")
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
    check(sum(counts.values()) == steps*batch_size and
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
    p.add_argument("phase", choices=PHASES)
    a = p.parse_args()
    train(a.seed, a.phase, a.run)
