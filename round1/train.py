"""Two offline adapters. Default is a load check. Pilot is a separate explicit action."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .adapter import A2, GROUPS, channels, inputs, masked_loss
from .backends import Backend
from .batch import Stream, load_pack
from .benchmark import CASES_DIGEST
from .codec import check, read_npz, sha256
from .prepare import load_json


def config(args):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("hy", "v2"), required=True)
    for name in ("pack", "dataset", "frozen", "weights", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--mode", choices=("load", "check", "pilot"), default="load")
    p.add_argument("--acceptance", type=Path, help="Owner acceptance for the exact pack / canonical release")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--frames", type=int, default=150)
    c = p.parse_args(args)
    c.updates = {"load": 0, "check": 200, "pilot": 2000}[c.mode]
    check(60 <= c.frames <= 300 and c.micro in (1, 2, 4, 8) and 0 < c.lr <= 1e-3, "budget")
    c.accum = 32//c.micro if c.mode == "pilot" else 1
    if c.mode == "pilot":
        check(c.acceptance is not None, "pilot requires confirmed #1 acceptance")
        accept = load_json(c.acceptance)
        check(accept["canonical30_accepted"] is True and accept["issue"] == "tw_video_pipline#1"
              and bool(accept["reviewer"].strip()) and bool(accept["evidence"].strip())
              and accept["train_manifest_sha256"] == sha256(c.pack/"manifest.json")
              and accept["max_updates_per_arm"] == 2000, "wrong or missing owner acceptance")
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


def draw(stream, backend, size, generator):
    ids, (x, valid, groups, lengths, state, policy, enabled), items = stream.batch(size)
    e = backend.embeddings(ids)
    noise = torch.randn(x.shape, generator=generator, device=x.device)
    u = torch.rand(size, generator=generator, device=x.device)
    xt, y, t = backend.pair(x, noise, u)
    z, ctx, missing, mask = inputs(x, xt, valid, groups, lengths, state, policy)
    return (z, t, valid, e), ctx, missing, y, mask & enabled, items


def reference_batch(stream, b, seed):
    ids, (x, valid, groups, lengths, state, policy, _), _items = stream.batch(4)
    h = torch.full_like(lengths, 20)
    e = b.embeddings(ids)
    g = torch.Generator(device=x.device).manual_seed(seed+1)
    noise = torch.randn(x.shape, generator=g, device=x.device)
    xt, _, t = b.pair(x, noise, torch.full((len(x),), .55, device=x.device))
    groups[:] = True
    def pack(ref, noisy, groups, support=state, intent=policy, external=None):
        z, ctx, missing, _ = inputs(ref, noisy, valid, groups, h, support, intent,
                                    external_support=external)
        return (z, t, valid, e), ctx, missing
    full = pack(x, xt, groups)
    upper = torch.zeros_like(groups)
    upper[:, :, 2:5] = True
    local = pack(x, xt, upper)
    visible = upper.index_select(-1, channels(x.shape[-1]).to(x.device))
    changed = torch.where(visible, x, 33.-x)
    alt = pack(changed, torch.where(visible, xt, -77.-xt), upper, 1.-state, 1.-policy)
    future = x.clone()
    future[:, 20:] = 123.
    hidden = pack(future, xt, groups)
    check(torch.equal(full[1], hidden[1]), "future label in prefix context")
    check(torch.equal(alt[0][0], local[0][0]) and torch.equal(alt[1], local[1])
          and torch.equal(alt[2], local[2]), "lower body leakage")
    # Keep prompt, noisy input, prefix and policy fixed and vary only an external reference.
    anchor = x[:, 19].clone()
    support_a = pack(x, xt, groups, external=anchor)
    support_b = pack(x, xt, groups, external=anchor.roll(1, 0))
    return full, local, alt, support_a, support_b


@torch.no_grad()
def diagnose(b, adapter, ref, base, updated):
    full, local, alt, support_a, support_b = ref
    def pred(pack):
        with adapter.enabled(pack[1], pack[2]):
            return b.predict(*pack[0]).float()
    with b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        disabled = b.predict(*full[0]).float()
        enabled = pred(full)
        leak = (pred(local)-pred(alt)).abs().max().item()
        responsiveness = (pred(support_a)[:, 20:]-pred(support_b)[:, 20:]).abs().max().item()
    off = float((disabled-base).abs().max())
    delta = float((enabled-base).abs().max())
    check(off == 0 and leak == 0, "baseline changed or forbidden lower-body leakage")
    check(np.isfinite([off, delta, leak, responsiveness]).all(), "nonfinite probe")
    if updated:
        check(delta > 0 and responsiveness > 0, "inactive adapter or support channel")
    else:
        check(delta == 0 and responsiveness == 0, "zero initialization mismatch")
    return dict(disabled_max=off, enabled_max=delta, leak_max=leak, support_max=responsiveness)


def gradients(ad):
    names = [k for k, v in ad.named_parameters() if v.grad is not None and v.grad.abs().max() > 0]
    return dict(active=len(names), total=len(list(ad.parameters())), missing="missing" in names,
                lora_down=sum(".down." in k for k in names), lora_up=sum(".up." in k for k in names),
                prefix_in="prefix_support_encoder.0.weight" in names,
                prefix_out="prefix_support_encoder.2.weight" in names)


def run(c):
    rows = load_pack(c.dataset, c.frozen, c.pack)
    check(not c.out.exists(), "use a fresh output directory")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1,
          "select exactly one offline GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    c.out.mkdir(parents=True, exist_ok=False)
    b = Backend(c, rows)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    def data(seed):
        return Stream(c.pack, rows, c.arm, b.stats, seed, c.frames, "cuda")
    stream = data(c.seed)
    ref = reference_batch(data(c.seed+1), b, c.seed)
    with torch.no_grad(), b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = b.predict(*ref[0][0]).float()
    ad = A2(b.model, c.arm, 32).cuda()
    before = diagnose(b, ad, ref, base, False)
    info = dict(arm=c.arm, mode=c.mode, seed=c.seed, updates=c.updates, frames=c.frames, lr=c.lr,
                micro=c.micro, accumulation=c.accum, effective_batch=c.micro*c.accum,
                config_sha256=b.config_sha, checkpoint_sha256=b.checkpoint, branch=b.branch,
                backbone_keys=b.keys, trainable=sum(v.numel() for v in ad.parameters()),
                groups=GROUPS, rank=32, mean_std_sha256=stream.stats,
                pack_sha256=sha256(c.pack/"manifest.json"), cases_sha256=CASES_DIGEST, initial=before,
                device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                source_counts=dict(Counter(r["pool"] for r in rows)),
                precision="bf16 autocast, fp32 parameters and gradients",
                attention_layernorm_fp32=c.arm == "v2", max_gradient_norm=1.,
                approval_sha256=sha256(c.acceptance) if c.acceptance else None,
                code={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    save_json(c.out/"config.json", info)
    print("loaded", b.branch, info["trainable"], before, flush=True)
    if not c.updates:
        ad.remove()
        return
    params = list(ad.parameters())
    initial = {name: p.detach().clone() for name, p in ad.named_parameters()}
    optimizer = torch.optim.AdamW(params, lr=c.lr, weight_decay=.01)
    generator = torch.Generator(device="cuda").manual_seed(c.seed)
    records, probes, checkpoints = [], {}, {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (c.out/"steps.jsonl").open("x", encoding="utf8") as log:
        for step in range(1, c.updates+1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            observations = 0
            samples = []
            for _ in range(c.accum):
                batch, ctx, missing, y, mask, items = draw(stream, b, c.micro, generator)
                with b.precision(), ad.enabled(ctx, missing), torch.autocast("cuda", dtype=torch.bfloat16):
                    yhat = b.predict(*batch)
                loss = masked_loss(yhat, y, mask)/c.accum
                check(torch.isfinite(loss).item(), "nonfinite loss")
                loss.backward()
                loss_sum += float(loss.detach())
                observations += int(mask.sum())
                samples.extend(items)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
            check(norm > 0 and all(p.grad is None for p in b.model.parameters()), "backbone gradient")
            if step in (1, 2, 20, c.updates):
                probes[step] = gradients(ad)
            optimizer.step()
            record = dict(step=step, loss=loss_sum, grad_norm_before_clip=norm, supervised=observations,
                          samples=samples)
            log.write(json.dumps(record, allow_nan=False)+"\n")
            log.flush()
            records.append([loss_sum, norm, observations])
            if step in (1, 2) or step % 50 == 0:
                print("update", step, round(loss_sum, 5), round(norm, 5),
                      "elapsed_s", round(time.perf_counter()-start, 1), flush=True)
            if step in (500, 1000, c.updates):
                path = c.out/f"adapter_{step:04d}.npz"
                checkpoints[step] = save_delta(path, ad)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    check(all(torch.isfinite(v).all() for s in optimizer.state.values() for v in s.values()
              if torch.is_tensor(v)), "nonfinite optimizer")
    changes = {name: float((p.detach()-initial[name]).abs().max()) for name, p in ad.named_parameters()}
    check(all(v > 0 and np.isfinite(v) for v in changes.values()), "unchanged trainable tensor")
    check(probes[1]["prefix_out"] and probes[1]["lora_up"] == len(ad.lora)
          and any(q["prefix_in"] and q["lora_down"] == len(ad.lora) for q in probes.values()),
          "missing adapter gradients")
    final = diagnose(b, ad, ref, base, True)
    saved = {name: v.detach().clone() for name, v in ad.state_dict().items()}
    ad.remove()
    ad = A2(b.model, c.arm, 32).cuda()
    restore(path, ad)
    check(all(torch.equal(v, saved[name]) for name, v in ad.state_dict().items()), "reload error")
    check(diagnose(b, ad, ref, base, True) == final, "reload changed output")
    ad.remove()
    table = np.array(records)
    report = dict(**info, gradients=probes, changes=changes, final=final, reload_exact=True,
                  peak_training_gib=torch.cuda.max_memory_allocated()/2**30, elapsed_s=elapsed,
                  sample_order_sha256=stream.chain.hexdigest(), distinct_sources=len(stream.ids),
                  exposures=dict(stream.counts), future_frames=dict(stream.exposure),
                  loss_min_max=[float(table[:, 0].min()), float(table[:, 0].max())],
                  grad_min_max=[float(table[:, 1].min()), float(table[:, 1].max())],
                  observed_features=int(table[:, 2].sum()), checkpoints=checkpoints)
    save_json(c.out/"verified.json", report)
    print("verified", final, "sample order", report["sample_order_sha256"], flush=True)


if __name__ == "__main__":
    run(config(None))
