"""Train only the final contact velocity. All original Lite and R5 weights remain frozen."""
import argparse
from collections import Counter
import hashlib
import math
import json
import time

import numpy as np
import torch

from round1.codec import check, sha256
from round3.intent import EXPRESS, QUIET, CHANGE
from round3.protocol import write, load_json
from round5.batch import DATA
from round5.clean import digest
from round5.sample import verified
from .config import output, PARENT, SEEDS, STEPS, code_id
from .contact import ContactVelocity
from .plane import geometry
from .objective import objective

SLOTS = {"rise": (8, CHANGE), "express": (5, EXPRESS), "hold": (3, QUIET)}
LR = .002
INPUTS = ("train", "objective", "contact", "plane", "config", "rollout")


def source():
    return code_id(*INPUTS)


def load_proposals():
    from .rollout import collect, schedule
    base = output() / "rollout"
    spec = load_json(base / "manifest.json")
    check(not spec["probe"] and spec["parent"] == PARENT and spec["data"] == DATA
          and spec["source"] == code_id("rollout", "config"), "stale rollouts")
    rows = load_json(base / "rows.json")
    entries, past = collect()
    check(rows == schedule(entries, False) and digest(rows) == spec["rows"], "training identity changed")
    cache, n = {}, 0
    for name, item in spec["files"].items():
        f = base / name
        check(name == f"proposal_{len(cache):04d}.npy" and n == item["start"]
              and sha256(f) == item["sha256"], "proposal file order or digest")
        x = np.load(f, allow_pickle=False)
        batch = rows[n:n+item["size"]]
        check(np.array_equal(x[:, :20], np.stack([past[r["prefix_id"]]["hy"] for r in batch]))
              and all(r["frames"] == x.shape[1]-20 for r in batch)
              and x.dtype == np.float32 and np.isfinite(x).all(), "wrong motion")
        cache[name] = x[:, 19:].copy()
        n += len(x)
    check(n == spec["count"] == len(rows), "proposal count")
    ptr = 0
    bins, counts = {}, Counter()
    clips = [c for v in cache.values() for c in v]
    for length in (90, 180):
        for kind in SLOTS:
            use = [i for i, r in enumerate(rows) if r["frames"] == length
                   and r["part"] == "fit" and r["kind"] == kind]
            x = torch.tensor(np.stack([clips[i] for i in use]), device="cuda")
            check(x.shape[1:] == (length + 1, 201), "wrong training length")
            bins[length, kind] = (x, np.array(use))
            counts[kind] += len(use)
            ptr += len(use)
    check(ptr == sum(r["part"] == "fit" for r in rows), "fit rows missing")
    return bins, dict(counts), sha256(base / "manifest.json")


def batch(bins, step, rng):
    n = (90, 180)[step % 2]
    frames, labels, ids = [], [], []
    for role, (slots, kind) in SLOTS.items():
        x, source_ids = bins[n, role]
        idx = rng.choice(len(x), slots, replace=False)
        frames.append(x.index_select(0, torch.as_tensor(idx, device=x.device)))
        labels.extend([kind] * slots)
        ids.extend(source_ids[idx].tolist())
    return torch.cat(frames), torch.tensor(labels, device=x.device), ids


def snapshot(path, model):
    with path.open("xb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    return sha256(path)


def reload_model(path, device):
    model = ContactVelocity(geometry()).to(device)
    with np.load(path, allow_pickle=False) as a:
        model.load_state_dict({k: torch.tensor(a[k], device=device) for k in a.files}, strict=True)
    return model.eval()


def weights(seed, device="cuda"):
    check(seed in SEEDS, "unregistered training seed")
    d = output() / str(seed)
    result = load_json(d / "verified.json")
    path = d / "contact_4000.npz"
    check(result["steps"] == STEPS and result["seed"] == seed and result["parent"] == PARENT
          and result["recipe"] == source() and result["reload_exact"]
          and result["sha256"] == sha256(path) and
          result["manifest"] == sha256(output() / "rollout/manifest.json"), "unverified head")
    return reload_model(path, device), result

def run(seed, update):
    check(torch.cuda.device_count() == 1, "use a single offline GPU")
    check(sha256(verified("r5_4k")[0]) == PARENT, "unexpected teacher")
    if seed != SEEDS[0]:
        gate = load_json(output() / str(SEEDS[0]) / "decision.json")
        check(gate["passed"] and gate["seed"] == SEEDS[0], "4k gate has not passed")
    d = output() / str(seed)
    d.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    buckets, counts, manifest = load_proposals()
    model = ContactVelocity(geometry()).cuda()
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    cfg = dict(parent=PARENT, manifest=manifest, seed=seed, recipe=source(), fit=counts, slots=SLOTS,
               lr=LR, precision="FP32", fps=30, steps=STEPS, params=sum(t.numel() for t in initial.values()),
               torch=str(torch.__version__), device=torch.cuda.get_device_name(), clip=1., optimizer="AdamW")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.002)
    if update:
        checked = load_json(d / "preflight.json")
        check(checked["fingerprint"] == digest(cfg), "missing or obsolete dry run")
        write(d / "config.json", cfg)
    start = time.perf_counter()
    ledger, seen = hashlib.sha256(), set()
    with (d / ("steps.jsonl" if update else "load.jsonl")).open("x") as log:
        for step in range(1, 1+(STEPS if update else 1)):
            x, kind, ids = batch(buckets, step, rng)
            ledger.update(np.array(ids, dtype="<i4").tobytes())
            seen.update(ids)
            opt.zero_grad(set_to_none=True)
            loss, values = objective(model, x, kind)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            check(norm.item() > 0 and torch.isfinite(loss).item(), "nonfinite or zero update")
            terms = torch.stack(list(values.values())).tolist()
            lr = LR*(.05+.95*.5*(1.+math.cos(math.pi*(step-1)/STEPS)))
            record = dict(step=step, loss=loss.item(), norm=norm.item(), lr=lr,
                          terms=dict(zip(values, terms)), indices=ids)
            log.write(json.dumps(record, allow_nan=False)+"\n")
            if step == 1:
                grad = {k: float(v.grad.abs().max()) for k, v in model.named_parameters()}
                check(all(v > 0 and math.isfinite(v) for v in grad.values()), "inactive parameter")
                if not update:
                    write(d/"preflight.json", dict(fingerprint=digest(cfg), config=cfg,
                          gradients=grad, first=record, updates=0))
                    print("PREFLIGHT_PASS", cfg["params"], record["loss"], grad)
                    return
                check(record == checked["first"], "preflight and first update disagree")
            opt.param_groups[0]["lr"] = lr
            opt.step()
            if step == 1 or step % 100 == 0:
                log.flush()
                print(step, round(record["loss"], 5), round(record["norm"], 5),
                      "elapsed", round(time.perf_counter()-start, 2))
    changes = {k: float((p.detach()-initial[k]).abs().max()) for k,p in model.named_parameters()}
    check(all(0 < v < math.inf for v in changes.values()) and len(seen) == sum(counts.values()),
          "inactive weights or incomplete sampling")
    path = d / "contact_4000.npz"
    checksum = snapshot(path, model)
    with torch.no_grad():
        restored = reload_model(path, "cuda")
        check(torch.equal(restored(x, kind), model.eval()(x, kind)) and all(
            torch.equal(restored.state_dict()[k], t) for k, t in model.state_dict().items()), "reload error")
    write(d/"verified.json", dict(**cfg, reload_exact=True, sha256=checksum, changes=changes,
          unique=len(seen), sampling_sha256=ledger.hexdigest(), log=sha256(d/"steps.jsonl"),
          elapsed_s=time.perf_counter()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("VERIFIED", seed, checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", required=True, type=int, choices=SEEDS)
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    run(args.seed, args.run)
