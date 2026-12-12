"""One Lite repair pilot; expansion requires a verified passing result at 2k."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from round1.backends import Backend
from round1.codec import check, sha256
from round3.batch import SLOTS
from round3.protocol import DATA as DATASET, PACK, CB, load_json
from round3.train import (code_id as prior_code, save_json, save_delta, restore, gradients,
                          reference, materialize, nulls)
from .baselines import datasets, OUT, PROTOCOL
from .batch import DATA, WindowStream, load_data
from .control import Lite, isolated
from .objective import forward, FIELDS
from .rules import TRIAL, REPEAT, RULE

ROOT = OUT/"training"


def code_id():
    files = ("train", "batch", "windows", "prepare", "control", "objective", "geometry", "rules")
    return dict(prior_code(), **{"round4/"+k: sha256(Path(__file__).with_name(k+".py"))
                                  for k in files})


def config(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("load", "pilot", "extend", "repeat"), default="load")
    p.add_argument("--seed", type=int, choices=(TRIAL, REPEAT), default=TRIAL)
    c = p.parse_args(argv)
    check((c.seed == TRIAL or c.mode in ("repeat", "load")) and
          (c.mode != "repeat" or c.seed == REPEAT), "unplanned seed")
    c.arm, c.dataset, c.weights = "hy", DATASET, Path(os.environ["HYC"])
    c.lr, c.head_lr, c.skip_lr = 6.e-5, .0015, .006
    c.micro, c.accum, c.frames = 8, 4, 360
    c.updates = dict(load=0, pilot=2000, extend=10000, repeat=10000)[c.mode]
    c.out = ROOT/(c.mode+"-"+str(c.seed))
    return c


def authorize(c):
    check(not c.out.exists() and torch.cuda.device_count() == 1, "need a new output + one offline GPU")
    datasets()
    if c.updates:
        a = load_json(ROOT/("load-"+str(c.seed))/"checked.json")
        check(a["seed"] == c.seed and a["code"] == code_id() and a["data"] == DATA
              and a["protocol"] == PROTOCOL and a["updates"] == 0 and a["rule"] == RULE,
              "missing current no-update check")
    if c.updates > RULE["updates"]:
        from .compare import verify_decision
        check(verify_decision(), "pilot not promoted")


@torch.no_grad()
def probe(b, ad, stream, refs, base, updated=False):
    def one(item):
        batch, ctx, mode = item
        z, t = batch[:2]
        cache = ad.reference(ctx[0], *mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            teacher = b.predict(*batch).float()
            with ad.enabled(*ctx):
                raw = b.predict(*batch).float()
        v, _ = ad.field(raw, z, t, cache, teacher, stream.mu, stream.std, stream.active, stream.rest)
        return v, raw, teacher

    on, raw, orig = one(refs[0])
    switch, local, corrupt = [one(r)[0] for r in refs[1:]]
    bypass = isolated(raw, orig, torch.ones(len(orig), dtype=torch.bool, device=orig.device))
    stats = dict(disabled=float((base-orig).abs().max()), bypass=float((bypass-base).abs().max()),
                 leakage=float((local-corrupt).abs().max()), raw=float((raw-base).abs().max()),
                 condition=float((on[:, 20:96]-switch[:, 20:96]).abs().max()))
    check(np.isfinite(list(stats.values())).all() and not any(
          stats[k] for k in ("disabled", "bypass", "leakage")) and stats["condition"] > 0
          and (stats["raw"] > 0) == updated, "leakage, disabled or initial delta failure")
    return stats


def resume(c, ad, opt, stream, gen, generator_order):
    if c.mode != "extend":
        return 0
    parent = ROOT/("pilot-"+str(c.seed))
    info = load_json(parent/"verified.json")
    last = RULE["updates"]
    path = parent/f"adapter_{last:04d}.npz"
    state = parent/"continuation.pt"
    check(info["checkpoints"][str(last)] == sha256(path) and info["resume_sha256"] == sha256(state)
          and info["seed"] == c.seed and info["code"] == code_id(), "wrong pilot or optimizer")
    restore(path, ad)
    saved = torch.load(state, weights_only=True, map_location="cpu")
    opt.load_state_dict(saved["optimizer"])
    gen.set_state(saved["generator"])
    torch.set_rng_state(saved["cpu"])
    torch.cuda.set_rng_state(saved["gpu"])
    for _ in range(last*c.accum):
        stream.batch(c.micro)
    check(generator_order() == info["order"], "sampler resume drift")
    return last


def train(c, b, ad, stream, null, refs, base, meta):
    all_params = list(ad.parameters())
    gen = torch.Generator(device="cuda").manual_seed(c.seed)

    def update_batch():
        items, total, count = [], 0., 0
        sums = torch.zeros(len(FIELDS), device="cuda")
        for _ in range(c.accum):
            pack = materialize(stream, b, c.micro, gen, null)
            loss, parts = forward(pack, stream, b, ad)
            check(torch.isfinite(loss).item() and torch.isfinite(parts).all().item(), "invalid loss")
            (loss/c.accum).backward()
            total += float(loss.detach())/c.accum
            sums += parts
            count += int((pack[2][2] & stream.active).sum())
            items.extend(pack[-1])
        sums[:-2] /= c.accum
        norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1., error_if_nonfinite=True))
        check(norm > 0 and all(p.grad is None for p in b.model.parameters()), "backbone gradient")
        return dict(loss=total, norm=norm, terms=dict(zip(FIELDS, sums.tolist())),
                    observed=count, samples=items)

    if not c.updates:
        preflight = update_batch()
        g = gradients(ad)
        check(g["prefix_out"] and g["lora_up"] == len(ad.lora) and ad.skip.grad.abs().max() > 0
              and ad.elevation[-1].weight.grad.abs().max() > 0 and preflight["terms"]["teacher_rows"] > 0,
              "preflight gradient coverage")
        save_json(c.out/"checked.json", dict(**meta, probe=preflight, gradients=g,
                  order=stream.chain.hexdigest(), peak_gib=torch.cuda.max_memory_allocated()/2**30))
        print("PREFLIGHT_PASS", g, preflight["terms"], flush=True)
        return

    initial = {k: v.detach().clone() for k, v in ad.named_parameters()}
    other = [v for k, v in ad.named_parameters() if k != "skip" and not k.startswith("elevation.")]
    opt = torch.optim.AdamW([{"params": other, "lr": c.lr},
                             {"params": [ad.skip], "lr": c.skip_lr, "weight_decay": 0.},
                             {"params": ad.elevation.parameters(), "lr": c.head_lr}], weight_decay=.01)
    start = resume(c, ad, opt, stream, gen, lambda: stream.chain.hexdigest())
    checks, probes, sums, losses = {}, {}, Counter(), []
    torch.cuda.synchronize()
    began = time.perf_counter()
    with (c.out/"steps.jsonl").open("x", encoding="utf-8") as log:
        for step in range(start+1, c.updates+1):
            opt.zero_grad(set_to_none=True)
            result = update_batch()
            if step in (1, 2, 20, start+1, c.updates):
                probes[step] = gradients(ad)
            if step == 1:
                check(stream.chain.hexdigest() == load_json(ROOT/("load-"+str(c.seed))/
                      "checked.json")["order"], "sample order changed")
            opt.step()
            log.write(json.dumps(dict(step=step, **result), allow_nan=False)+"\n")
            log.flush()
            sums.update(result["terms"])
            losses.append([result["loss"], result["norm"]])
            if step in (1, 2, start+1) or step % 50 == 0:
                print("update", step, round(result["loss"], 5), round(result["norm"], 5),
                      "teacher", round(result["terms"]["teacher"], 7),
                      "elapsed", round(time.perf_counter()-began, 1), flush=True)
            if step in (500, 1000, 2000, 5000, c.updates):
                path = c.out/f"adapter_{step:04d}.npz"
                checks[step] = save_delta(path, ad)
                p = probe(b, ad, stream, refs, base, True)
                save_json(c.out/f"probe_{step:04d}.json", dict(step=step, delta=checks[step],
                          order=stream.chain.hexdigest(), future=dict(stream.exposure), **p))
                print("probe", step, p, flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-began
    check(all(torch.isfinite(v).all() for s in opt.state.values() for v in s.values()
              if torch.is_tensor(v)), "nonfinite optimizer")
    changes = {k: float((p.detach()-initial[k]).abs().max()) for k, p in ad.named_parameters()}
    check(all(v > 0 and np.isfinite(v) for v in changes.values()), "unchanged parameter")
    check(any(g["prefix_in"] and g["lora_down"] == g["lora_up"] == len(ad.lora)
              for g in probes.values()) and sums["teacher"] > 0 and sums["penetration"] > 0,
          "missing gradient, velocity anchor or foot supervision")
    resume_sha = None
    if c.mode == "pilot":
        bag = c.out/"continuation.pt"
        torch.save(dict(optimizer=opt.state_dict(), generator=gen.get_state(), cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state()), bag)
        resume_sha = sha256(bag)
    saved = {k: v.detach().clone() for k, v in ad.state_dict().items()}
    ad.remove()
    fresh = Lite(b.model).cuda()
    restore(path, fresh)
    check(all(torch.equal(v, saved[name]) for name, v in fresh.state_dict().items())
          and probe(b, fresh, stream, refs, base, True) == p, "adapter reload error")
    fresh.remove()
    check(stream.counts["history"]+stream.counts["no_history"] == c.updates*32
          and all(stream.counts[k] == n*c.updates for k, n in SLOTS.items()), "sampling drift")
    report = dict(**meta, continued_from=start, elapsed_s=elapsed, reload_exact=True, final=p,
                  checkpoints=checks, resume_sha256=resume_sha, order=stream.chain.hexdigest(),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30, probes=probes, changes=changes,
                  terms_summed=dict(sums), exposures=dict(stream.counts), future=dict(stream.exposure),
                  actions=dict(stream.labels), distinct=len(stream.ids), log_sha256=sha256(c.out/"steps.jsonl"),
                  min_loss_grad=np.min(losses, 0).tolist(), max_loss_grad=np.max(losses, 0).tolist())
    save_json(c.out/"verified.json", report)
    print("TRAIN_VERIFIED", c.updates, checks[c.updates], elapsed, flush=True)


def run(c):
    authorize(c)
    torch.set_num_threads(4)
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    data = OUT/"data"
    rows = load_data(c.dataset, CB/"frozen_v1", PACK, data)
    c.out.mkdir(parents=True, exist_ok=False)
    prompts = list(dict.fromkeys(r["text"] for r in rows))
    index = {p: i for i, p in enumerate(prompts)}
    b = Backend(c, [{"text": p} for p in prompts])
    b.lookup = [index[r["text"]] for r in rows]
    null = nulls(b)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stream = WindowStream(PACK, data, rows, b.stats, c.seed)
    refs = reference(stream, b, c.seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = b.predict(*refs[0][0]).float()
    ad = Lite(b.model).cuda()
    initial = probe(b, ad, stream, refs, base)
    meta = dict(seed=c.seed, arm="hy", mode=c.mode, data=DATA, protocol=PROTOCOL, rule=RULE,
                config=b.config_sha, checkpoint=b.checkpoint, branch=b.branch, stats=stream.stats,
                code=code_id(), initial=initial, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), rank=32, targets=len(ad.lora),
                parameters=sum(p.numel() for p in ad.parameters()), updates=c.updates,
                micro=c.micro, accum=c.accum, batch=c.micro*c.accum, lr=c.lr, skip_lr=c.skip_lr,
                head_lr=c.head_lr, frames=c.frames, precision="bf16 autocast; fp32 trainables",
                clip=1., optimizer="AdamW", slots=SLOTS, drop=.1, prompts=len(index),
                source_counts=dict(Counter(r["pool"] for r in rows)))
    save_json(c.out/"config.json", meta)
    print("LOADED", meta["parameters"], initial, flush=True)
    try:
        train(c, b, ad, stream, null, refs, base, meta)
    finally:
        ad.remove()


if __name__ == "__main__":
    run(config())
