"""One offline 4000-update trajectory, verified at 2000 and 4000. No longer run option."""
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
from round3.protocol import DATA as DATASET, load_json
from round3.train import save_json, save_delta, restore, gradients, reference, materialize, nulls
from round4.baselines import PROTOCOL
from round4.control import isolated
from round4.train import code_id as prior_code
from .batch import DATA, AUDIT, LABELS, Stream, training_rows
from .clean import project
from .student import Student
from .objective import forward, FIELDS, COUNTS

SEED = 20261212
MILESTONES = (2000, 4000)


def code_id():
    files = ("train", "batch", "phase", "clean", "text", "student", "objective")
    return dict(prior_code(), **{"round5/"+k: sha256(Path(__file__).with_name(k+".py"))
                                 for k in files})


def config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("load", "train"), default="load")
    c = parser.parse_args(argv)
    c.arm, c.dataset, c.weights = "hy", DATASET, Path(os.environ["HYC"])
    c.lr, c.head_lr, c.skip_lr, c.aux_lr = 5.e-5, .0015, .006, .002
    c.micro, c.accum, c.frames, c.seed = 8, 4, 360, SEED
    c.updates = MILESTONES[-1] if c.mode == "train" else 0
    c.out = project()/c.mode
    return c


def authorize(c):
    check(not c.out.exists() and torch.cuda.device_count() == 1, "need fresh output and one offline GPU")
    if c.updates:
        p = load_json(project()/"load/checked.json")
        check(p["seed"] == SEED and p["code"] == code_id() and p["data"] == DATA
              and p["protocol"] == PROTOCOL and p["updates"] == 0 and p["labels"] == LABELS
              and p["audit"] == AUDIT and p["batch"] == 32, "preflight required")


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
        v, _ = ad.velocity(raw, z, t, cache, stream.mu, stream.std, stream.active, stream.rest)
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
        sums[:-COUNTS] /= c.accum
        norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1., error_if_nonfinite=True))
        check(norm > 0 and all(p.grad is None for p in b.model.parameters()), "backbone gradient")
        return dict(loss=total, norm=norm, terms=dict(zip(FIELDS, sums.tolist())),
                    observed=count, samples=items)

    if not c.updates:
        preflight = update_batch()
        g = gradients(ad)
        check(g["prefix_out"] and g["lora_up"] == len(ad.lora) and ad.skip.grad.abs().max() > 0
              and ad.elevation[-1].weight.grad.abs().max() > 0 and preflight["terms"]["teacher_rows"] > 0
              and preflight["terms"]["upper_rows"] > 0 and ad.articulation.net[-1].weight.grad.abs().max() > 0,
              "preflight gradient coverage")
        save_json(c.out/"checked.json", dict(**meta, probe=preflight, gradients=g,
                  order=stream.chain.hexdigest(), peak_gib=torch.cuda.max_memory_allocated()/2**30))
        print("PREFLIGHT_PASS", g, preflight["terms"], flush=True)
        return

    initial = {k: v.detach().clone() for k, v in ad.named_parameters()}
    other = [v for k, v in ad.named_parameters() if k != "skip" and not k.startswith(("elevation.", "articulation."))]
    opt = torch.optim.AdamW([{"params": other, "lr": c.lr},
                             {"params": [ad.skip], "lr": c.skip_lr, "weight_decay": 0.},
                             {"params": ad.elevation.parameters(), "lr": c.head_lr},
                             {"params": ad.articulation.parameters(), "lr": c.aux_lr}], weight_decay=.01)
    checks, probes, sums, losses = {}, {}, Counter(), []
    torch.cuda.synchronize()
    began = time.perf_counter()
    with (c.out/"steps.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, c.updates+1):
            opt.zero_grad(set_to_none=True)
            result = update_batch()
            if step in (1, 2, 20, 2000, c.updates):
                probes[step] = gradients(ad)
            if step == 1:
                check(stream.chain.hexdigest() == load_json(project()/"load/checked.json")["order"], "sample order changed")
            opt.step()
            log.write(json.dumps(dict(step=step, **result), allow_nan=False)+"\n")
            log.flush()
            sums.update(result["terms"])
            losses.append([result["loss"], result["norm"]])
            if step in (1, 2) or step % 50 == 0:
                print("update", step, round(result["loss"], 5), round(result["norm"], 5),
                      "teacher", round(result["terms"]["upper_teacher"], 7),
                      "elapsed", round(time.perf_counter()-began, 1), flush=True)
            if step in MILESTONES:
                path = c.out/f"adapter_{step:04d}.npz"
                checks[step] = save_delta(path, ad)
                p = probe(b, ad, stream, refs, base, True)
                clone = Student(b.model).cuda()
                try:
                    restore(path, clone)
                    check(all(torch.equal(v, ad.state_dict()[k]) for k, v in clone.state_dict().items())
                          and probe(b, clone, stream, refs, base, True) == p, "reload error")
                finally:
                    clone.remove()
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
              for g in probes.values()) and sums["teacher"] > 0 and sums["penetration"] > 0
          and min(sums["upper_teacher"], sums["phase"], sums["local_elements"]) > 0,
          "missing gradient, velocity anchor or foot supervision")
    check(stream.counts["history"]+stream.counts["no_history"] == c.updates*32
          and all(stream.counts[k] == n*c.updates for k, n in SLOTS.items()), "sampling drift")
    report = dict(**meta, elapsed_s=elapsed, reload_exact=True, final=p,
                  checkpoints=checks, order=stream.chain.hexdigest(),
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
    rows = training_rows()
    c.out.mkdir(parents=True, exist_ok=False)
    prompts = list(dict.fromkeys(r["text"] for r in rows))
    index = {p: i for i, p in enumerate(prompts)}
    b = Backend(c, [{"text": p} for p in prompts])
    b.lookup = [index[r["text"]] for r in rows]
    null = nulls(b)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stream = Stream(rows, b.stats, c.seed)
    stream.unconditional = null[0]
    refs = reference(stream, b, c.seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = b.predict(*refs[0][0]).float()
    ad = Student(b.model).cuda()
    stream.attach(ad, b, index)
    initial = probe(b, ad, stream, refs, base)
    meta = dict(seed=c.seed, arm="hy", mode=c.mode, data=DATA, protocol=PROTOCOL, audit=AUDIT,
                labels=LABELS, labeled_windows=stream.exposed, aux_lr=c.aux_lr,
                config=b.config_sha, checkpoint=b.checkpoint, branch=b.branch, stats=stream.stats,
                code=code_id(), initial=initial, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), rank=32, targets=len(ad.lora),
                parameters=sum(p.numel() for p in ad.parameters()), updates=c.updates,
                micro=c.micro, accum=c.accum, batch=c.micro*c.accum, lr=c.lr, skip_lr=c.skip_lr,
                head_lr=c.head_lr, frames=c.frames, precision="bf16 autocast, fp32 trainables",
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
