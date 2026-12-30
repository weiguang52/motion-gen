"""Replay the seven high-gradient draws without an optimizer on frozen snapshots.

The original per-update parameter values were not saved. This diagnoses sensitivity
to one auxiliary loss on identical draws. It cannot reproduce the historical gradient.
"""
import json

import numpy as np
import torch

from round1.backends import Backend
from round1.codec import check, sha256
from round3.protocol import load_json, write
from round3.train import materialize, nulls, restore
from round4.control import keep_history
from .batch import Stream, training_rows
from .clean import project
from .objective import FIELDS, forward, local_velocity
from .sample import STEPS, verified
from .student import Student
from .train import config


def branch(pack, stream, b, student):
    """Recalculate the same term from the two network outputs. No parameter updates."""
    activations = []
    handle = b.model.register_forward_hook(lambda m, a, v: activations.append(v))
    try:
        total, terms = forward(pack, stream, b, student)
    finally:
        handle.remove()
    check(len(activations) == 2 and not activations[0].requires_grad and activations[1].requires_grad,
          "wrong teacher/student order")
    batch, _, xy, mode, _ = pack
    _, _, _, emb = batch
    active = xy[2] & stream.active
    express = keep_history(*mode)[2]
    cond = (emb[0] != stream.unconditional).flatten(1).any(-1)
    local, mask = local_velocity(activations[1].float(), activations[0].float(),
                                 active, express, cond, student.part)
    check(torch.equal(local.detach(), terms[FIELDS.index("upper_teacher")]), "distillation term drift")
    return total, total-2.5*local, terms, mask.flatten(1).any(-1)


def grad(loss, params, retain):
    values = torch.autograd.grad(loss/4., params, allow_unused=True, retain_graph=retain)
    return torch.cat([(p if p is not None else torch.zeros_like(t)).flatten()
                      for p, t in zip(values, params)])


def evaluate(packs, stream, b, ad, row):
    params = list(ad.parameters())
    full = minus = None
    nseen = 0
    local = []
    for pack in packs:
        loss, no_kd, terms, which = branch(pack, stream, b, ad)
        first = grad(loss, params, True)
        second = grad(no_kd, params, False)
        full = first if full is None else full+first
        minus = second if minus is None else minus+second
        local.append(float(terms[FIELDS.index("upper_teacher")]))
        nseen += int(which.sum())
    check(nseen == row["terms"]["upper_rows"], "lost match with conditional samples")
    norms = torch.stack([v.norm() for v in (full, minus, full-minus)])
    check(torch.isfinite(norms).all() and nseen > 0 and not any(
          p.grad is not None for p in params), "unintended gradient accumulation")
    return dict(full=float(norms[0]), without_local=float(norms[1]), difference=float(norms[2]),
                conditional=nseen, local=float(np.mean(local)))


def discard(generator, n):
    # Match materialize exactly, including the generator advances for dropout and noise.
    torch.rand((n, 1, 1), generator=generator, device="cuda")
    torch.rand(n, generator=generator, device="cuda")
    torch.randn((n, 360, 201), generator=generator, device="cuda")


def run():
    cfg = config([])
    check(torch.cuda.device_count() == 1 and cfg.micro == 8 and cfg.accum == 4, "offline replay only")
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    root = project()
    log = root/"train/steps.jsonl"
    snapshots = {k: verified(k)[0] for k in STEPS}
    audit = load_json(root/"training_audit.json")
    check(sha256(log) == load_json(root/"train/verified.json")["log_sha256"], "ledger drift")
    peaks = {v["step"] for part in audit["stability"] for v in part["grad_peaks"]}
    check(peaks and not peaks.intersection({i-1 for i in peaks}) and min(peaks) > 1,
          "need disjoint neighboring updates")
    chosen = peaks | {i-1 for i in peaks}
    rows = training_rows()
    prompts = list(dict.fromkeys(r["text"] for r in rows))
    index = {p: i for i, p in enumerate(prompts)}
    b = Backend(cfg, [{"text": p} for p in prompts])
    b.lookup = [index[r["text"]] for r in rows]
    null = nulls(b)
    stream = Stream(rows, b.stats, cfg.seed)
    stream.unconditional = null[0]
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)
    model = Student(b.model).cuda().eval()
    probes = []
    try:
        with log.open() as fp:
            for step, line in enumerate(fp, 1):
                record = json.loads(line)
                check(step == record["step"], "ledger order")
                packs, items = [], []
                for _ in range(cfg.accum):
                    if step not in chosen:
                        _, _, used = stream.batch(cfg.micro)
                        discard(gen, cfg.micro)
                    else:
                        pack = materialize(stream, b, cfg.micro, gen, null)
                        used = pack[-1]
                        packs.append(pack)
                    items.extend(used)
                check(items == record["samples"], "data or mask divergence")
                if step in chosen:
                    out = dict(step=step, spike=step in peaks, observed=record["norm"])
                    for k, path in snapshots.items():
                        restore(path, model)
                        out[k] = evaluate(packs, stream, b, model, record)
                    probes.append(out)
                    print("REPLAY", step, out["spike"], *[(round(out[k]["full"], 3),
                          round(out[k]["without_local"], 3)) for k in STEPS], flush=True)
        check(step == audit["updates"] and stream.chain.hexdigest() == audit["order"]
              and len(probes) == len(chosen), "missing exposure")
        check(all(verified(m)[0] == f for m, f in snapshots.items()), "snapshot changed")
    finally:
        model.remove()
    summary = {}
    for m in STEPS:
        groups = {}
        for key, high in (("high", True), ("adjacent", False)):
            subset = [r[m] for r in probes if r["spike"] == high]
            groups[key] = {k: float(np.median([x[k] for x in subset]))
                           for k in ("full", "without_local", "difference", "local")}
            groups[key]["lower"] = sum(x["full"] > x["without_local"] for x in subset)
            groups[key]["n"] = len(subset)
        summary[m] = groups
    write(root/"fixed_gradient.json", dict(updates=0, order=audit["order"], steps=probes,
          checkpoints={m: sha256(p) for m, p in snapshots.items()}, summary=summary))
    print("FROZEN_DIAGNOSTIC_OK", summary, flush=True)


if __name__ == "__main__":
    run()
