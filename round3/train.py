"""Offline only. Default is an integrity and forward/backward check without an optimizer."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from round1.adapter import GROUPS, known_mask
from round1.backends import Backend
from round1.benchmark import CASES_DIGEST
from round1.codec import check, read_npz, sha256
from round1.prepare import load_json
from .batch import Stream, load_pack, MAX_VALID, SLOTS
from .control import Controlled, condition
from .intent import EXPRESS, QUIET, CHANGE
from .objective import losses


def config(args):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("hy", "v2"), required=True)
    for name in ("pack", "dataset", "frozen", "weights", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--expected", required=True, help="Pinned training manifest SHA-256")
    p.add_argument("--mode", choices=("load", "pilot"), default="load")
    p.add_argument("--checks", type=Path, help="Folder with v2-load and hy-load checks")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--lr", type=float, default=7.5e-5)
    p.add_argument("--skip-lr", type=float, default=.008)
    p.add_argument("--micro", type=int, default=8)
    c = p.parse_args(args)
    c.updates = 2000 if c.mode == "pilot" else 0
    check(c.micro in (1, 2, 4, 8) and 0 < c.lr <= 1e-3 and 0 < c.skip_lr <= .02, "budget")
    c.accum = 32//c.micro
    c.frames = 360 if c.arm == "hy" else MAX_VALID
    return c


def save_json(path, info):
    with path.open("x", encoding="utf-8") as f:
        json.dump(info, f, allow_nan=False, indent=2, ensure_ascii=False)


def save_delta(path, adapter):
    with path.open("xb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in adapter.state_dict().items()})
    return sha256(path)


def restore(path, adapter):
    arrays = read_npz(path)
    check(all(np.isfinite(a).all() for a in arrays.values()), "invalid checkpoint")
    adapter.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)


def gradients(ad):
    names = [k for k, v in ad.named_parameters() if v.grad is not None and v.grad.abs().max() > 0]
    return dict(active=len(names), total=len(list(ad.parameters())), missing="missing" in names,
                lora_down=sum(".down." in k for k in names), lora_up=sum(".up." in k for k in names),
                prefix_in="prefix_support_encoder.0.weight" in names,
                prefix_out="prefix_support_encoder.2.weight" in names)


def code_id():
    root = Path(__file__).resolve().parents[1]
    files = ("round1/adapter", "round1/backends", "round1/codec", "round1/benchmark",
             "round3/train", "round3/control", "round3/batch", "round3/intent",
             "round3/objective", "round3/prepare", "round3/compose", "round3/metrics")
    return {k: sha256(root/(k+".py")) for k in files}


def nulls(b):
    if b.arm == "v2":
        return None
    params = torch.load(b.root/"latest.ckpt", map_location="cpu", mmap=True,
                        weights_only=True)["model_state_dict"]
    return tuple(params[k].float().cuda() for k in ("null_vtxt_feat", "null_ctxt_input"))


def materialize(stream, b, size, generator, null):
    ids, args, items = stream.batch(size)
    x, valid, groups, lengths, state, policy, kinds = args
    e = b.embeddings([b.lookup[i] for i in ids])
    # Train unconditional text branch with matched history, never add unmasked future context.
    drop = torch.rand((size, 1, 1), generator=generator, device=x.device) < .1
    u, v = null if null is not None else (0., 0.)
    e = (torch.where(drop, u, e[0].float()), torch.where(drop, v, e[1].float()), e[2])
    level = torch.rand(size, generator=generator, device=x.device)
    noise = torch.randn(x.shape, generator=generator, device=x.device)
    xt, y, t = b.pair(x, noise, level)
    z, ctx, missing, mask = condition(x, xt, valid, groups, lengths, state, policy)
    return (z, t, valid, e), (ctx, missing), (x, y, mask), (lengths, kinds, state, groups), items


def forward(pack, stream, b, ad):
    batch, ctx, xy, mode, _ = pack
    z, t, valid, _ = batch
    x, y, mask = xy
    skip = ad.reference(ctx[0], *mode, stream.mu, stream.std)
    with b.precision(), ad.enabled(*ctx), torch.autocast("cuda", dtype=torch.bfloat16):
        yhat = b.predict(*batch)
    pred = ad.correct(yhat.float(), z, t, skip)
    return losses(pred, y, x, z, t, mask, mode[0], valid, stream)


def reference(stream, b, seed):
    idx = [next(i for i, r in enumerate(stream.rows) if r["pool"] == k)
           for k in ("implicit", "still_pair", "rise_pair", "explicit")]
    e = b.embeddings([b.lookup[i] for i in idx])
    n = 360 if b.arm == "hy" else 96
    q = [stream.motion(stream.rows[i]) for i in idx]
    x = np.zeros((4, n, stream.dim), np.float32)
    for i, w in enumerate(q):
        x[i, :20] = w[:20]
    x = torch.as_tensor(x, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed+1)
    noise = torch.randn(x.shape, generator=gen, device="cuda")
    valid = torch.arange(n, device="cuda")[None].expand(4, -1) < 96
    lengths = torch.full((4,), 20, device="cuda")
    state = x.new_tensor([[0., 0., 1.]]).expand(4, -1)
    groups = torch.ones(4, n, len(GROUPS), dtype=torch.bool, device="cuda")
    kinds = torch.full_like(lengths, EXPRESS)
    _, _, t = b.pair(x, noise, x.new_full((4,), .5))

    def make(x, noise, groups, intent, kinds):
        policy = x.new_tensor([intent]).expand(4, -1)
        z, context, miss, mask = condition(x, noise, valid, groups, lengths, state, policy)
        return (z, t, valid, e), (context, miss), (lengths, kinds, state, groups)

    keep = [0., 1., 0.]
    ref = make(x, noise, groups, keep, kinds)
    release = make(x, noise, groups, [0., 0., 1.], torch.full_like(lengths, CHANGE))
    check(not release[1][0][..., stream.dim:2*stream.dim].any(), "anchor on rise")
    check(torch.equal(ref[0][0][:, :20], x[:, :20]) and torch.equal(ref[0][0], release[0][0]),
          "inconsistent history")
    if b.arm == "hy":
        check(ref[0][0].shape[1] == 360 and not valid[:, 96:].any(), "HY padding")
    mask = known_mask(stream.dim, ["right_arm"]).cuda().expand_as(groups)
    hidden = make(x, noise, mask, keep, kinds)
    x2, n2 = x.clone(), noise.clone()
    x2[..., :21] += 1.e3
    n2[..., :21] -= 1.e3
    alternate = make(x2, n2, mask, keep, kinds)
    return ref, release, hidden, alternate


@torch.no_grad()
def probe(b, ad, stream, refs, base, updated=False):
    def one(item):
        batch, ctx, mode = item
        skip = ad.reference(ctx[0], *mode, stream.mu, stream.std)
        with ad.enabled(*ctx):
            y = b.predict(*batch).float()
        return ad.correct(y, batch[0], batch[1], skip)
    with b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        off = b.predict(*refs[0][0]).float()
        on, other, local, alt = [one(r) for r in refs]
    values = dict(disabled_max=float((base-off).abs().max()), enabled_max=float((on-base).abs().max()),
                  leak_max=float((local-alt).abs().max()),
                  support_max=float((on[:, 20:96]-other[:, 20:96]).abs().max()))
    check(np.isfinite(list(values.values())).all() and not values["disabled_max"] and not values["leak_max"],
          "base drift, leakage or nonfinite output")
    check((values["enabled_max"] > 0) == updated and (values["support_max"] > 0) == updated,
          "condition or zero-init failure")
    return values


def run(c):
    rows = load_pack(c.dataset, c.frozen, c.pack, c.expected)
    check(not c.out.exists(), "use a new output folder")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "select a single offline GPU")
    if c.updates:
        check(c.checks is not None, "run both preflights before training")
        for arm in ("v2", "hy"):
            a = load_json(c.checks/(arm+"-load")/"checked.json")
            check(a["arm"] == arm and a["pack_sha256"] == c.expected and a["code"] == code_id()
                  and a["updates"] == 0 and a["micro"] == c.micro and a["seed"] == c.seed,
                  "stale preflight")
    torch.set_num_threads(4)
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    c.out.mkdir(parents=True, exist_ok=False)
    prompts = list(dict.fromkeys(r["text"] for r in rows))
    ids = {p: i for i, p in enumerate(prompts)}
    b = Backend(c, [{"text": p} for p in prompts])
    b.lookup = [ids[r["text"]] for r in rows]
    null = nulls(b)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stream = Stream(c.pack, rows, c.arm, b.stats, c.seed)
    refs = reference(stream, b, c.seed)
    with torch.no_grad(), b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = b.predict(*refs[0][0]).float()
    ad = Controlled(b.model, c.arm).cuda()
    before = probe(b, ad, stream, refs, base)
    info = dict(arm=c.arm, mode=c.mode, seed=c.seed, updates=c.updates, frames=c.frames, lr=c.lr,
                micro=c.micro, accumulation=c.accum, effective_batch=c.micro*c.accum,
                config_sha256=b.config_sha, checkpoint_sha256=b.checkpoint, branch=b.branch,
                backbone_keys=b.keys, trainable=sum(v.numel() for v in ad.parameters()),
                groups=GROUPS, rank=32, lora_layers=len(ad.lora), skip_lr=c.skip_lr,
                mean_std_sha256=stream.stats, pack_sha256=c.expected, cases_sha256=CASES_DIGEST,
                initial=before, device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                source_counts=dict(Counter(r["pool"] for r in rows)), slots=SLOTS, n_text=len(prompts),
                precision="bf16 autocast, fp32 parameters and gradients", text_drop=.10,
                attention_layernorm_fp32=c.arm == "v2", max_gradient_norm=1., code=code_id())
    save_json(c.out/"config.json", info)
    print("loaded", b.branch, info["trainable"], len(ad.lora), before, flush=True)
    params = list(ad.parameters())
    generator = torch.Generator(device="cuda").manual_seed(c.seed)
    if not c.updates:
        totals = []
        for _ in range(c.accum):
            pack = materialize(stream, b, c.micro, generator, null)
            loss, parts = forward(pack, stream, b, ad)
            check(torch.isfinite(loss).item(), "nonfinite preflight")
            (loss/c.accum).backward()
            totals.append(parts.cpu().tolist())
        grad = gradients(ad)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        check(grad["prefix_out"] and grad["lora_up"] == len(ad.lora) and norm > 0
              and ad.skip.grad is not None and ad.skip.grad.abs().max().item() > 0, "missing gradients")
        check(all(p.grad is None for p in b.model.parameters()), "backbone mutation")
        save_json(c.out/"checked.json", dict(**info, gradients=grad, norm=norm, parts=totals,
                  sequence=stream.chain.hexdigest(), peak=torch.cuda.max_memory_allocated()/2**30))
        print("PREFLIGHT_PASS", c.arm, norm, grad, stream.chain.hexdigest(), flush=True)
        ad.remove()
        return
    initial = {name: p.detach().clone() for name, p in ad.named_parameters()}
    optimizer = torch.optim.AdamW([{"params": [p for p in params if p is not ad.skip], "lr": c.lr},
                                   {"params": [ad.skip], "lr": c.skip_lr, "weight_decay": 0.}],
                                  weight_decay=.01)
    records, probes, checkpoints = [], {}, {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (c.out/"steps.jsonl").open("x", encoding="utf8") as log:
        for step in range(1, c.updates+1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            observations = 0
            samples = []
            detail = torch.zeros(5, device="cuda")
            for _ in range(c.accum):
                pack = materialize(stream, b, c.micro, generator, null)
                loss, parts = forward(pack, stream, b, ad)
                loss = loss/c.accum
                detail += parts/c.accum
                check(torch.isfinite(loss).item(), "nonfinite loss")
                loss.backward()
                loss_sum += float(loss.detach())
                observations += int((pack[2][2] & stream.active).sum())
                samples.extend(pack[-1])
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
            check(norm > 0 and all(p.grad is None for p in b.model.parameters()), "backbone gradient")
            if step in (1, 2, 20, c.updates):
                probes[step] = gradients(ad)
            optimizer.step()
            record = dict(step=step, loss=loss_sum, grad_norm_before_clip=norm, supervised=observations,
                          samples=samples, detail=detail.cpu().tolist())
            log.write(json.dumps(record, allow_nan=False)+"\n")
            log.flush()
            records.append([loss_sum, norm, observations])
            if step in (1, 2) or step % 50 == 0:
                print("update", step, round(loss_sum, 5), round(norm, 5),
                      "elapsed_s", round(time.perf_counter()-start, 1), flush=True)
            if step in (500, 1000, c.updates):
                path = c.out/f"adapter_{step:04d}.npz"
                checkpoints[step] = save_delta(path, ad)
                probe_data = probe(b, ad, stream, refs, base, True)
                save_json(c.out/f"probe_{step:04d}.json", dict(step=step, delta_sha256=checkpoints[step],
                          order=stream.chain.hexdigest(), future_frames=dict(stream.exposure), **probe_data))
                print("probe",step,probe_data,flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    check(all(torch.isfinite(v).all() for s in optimizer.state.values() for v in s.values()
              if torch.is_tensor(v)), "nonfinite optimizer")
    changes = {name: float((p.detach()-initial[name]).abs().max()) for name, p in ad.named_parameters()}
    check(all(v > 0 and np.isfinite(v) for v in changes.values()), "unchanged trainable tensor")
    check(probes[1]["prefix_out"] and probes[1]["lora_up"] == len(ad.lora)
          and any(q["prefix_in"] and q["lora_down"] == len(ad.lora) for q in probes.values()),
          "missing adapter gradients")
    final = probe(b, ad, stream, refs, base, True)
    saved = {name: v.detach().clone() for name, v in ad.state_dict().items()}
    ad.remove()
    ad = Controlled(b.model, c.arm).cuda()
    restore(path, ad)
    check(all(torch.equal(v, saved[name]) for name, v in ad.state_dict().items()), "reload error")
    check(probe(b, ad, stream, refs, base, True) == final, "reload changed output")
    ad.remove()
    check(stream.counts["history"]+stream.counts["no_history"] == 64000
          and all(stream.counts[k] == n*c.updates for k, n in SLOTS.items()), "unpaired sampling")
    table = np.array(records)
    report = dict(**info, gradients=probes, changes=changes, final=final, reload_exact=True,
                  peak_training_gib=torch.cuda.max_memory_allocated()/2**30, elapsed_s=elapsed,
                  sample_order_sha256=stream.chain.hexdigest(), distinct_segments=len(stream.ids), distinct_sources=len({r["group"] for r in rows if r["id"] in stream.ids}),
                  action_exposures=dict(stream.labels), exposures=dict(stream.counts), future_frames=dict(stream.exposure),
                  loss_min_max=[float(table[:, 0].min()), float(table[:, 0].max())],
                  grad_min_max=[float(table[:, 1].min()), float(table[:, 1].max())],
                  observed_features=int(table[:, 2].sum()), checkpoints=checkpoints)
    save_json(c.out/"verified.json", report)
    print("verified", final, "sample order", report["sample_order_sha256"], flush=True)


if __name__ == "__main__":
    run(config(None))
