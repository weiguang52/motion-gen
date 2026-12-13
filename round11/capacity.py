"""Fixed-state capacity probes, without gradient updates or data from acceptance.

The projections give *optimistic* error floors for this head at one diffusion
level, not limits on what the nonlinear 16-step system could ever learn.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from round1.codec import check
from round3.metrics import geodesic
from round3.protocol import write
from round4.geometry import matrices
from round9.binding import verified as r9
from round10.binding import verified as r10
from round10.field import Observations
from round10.learn import corrected
from .paths import SEEDS, root, code, device

LEVELS = (.25, .5, .875)


@lru_cache(None)
def interpolation(n):
    # Exactly the temporal basis of the W residual, including the last
    # partially valid bin and interpolation into the first zero-padded bin.
    check(1 <= n <= 180, "bad window")
    w = torch.eye(60, dtype=torch.float64).unsqueeze(0)
    return F.interpolate(w, scale_factor=3., mode="linear", align_corners=False)[0].T.numpy()[:n, :(n+2)//3]


@lru_cache(None)
def space(n):
    return np.linalg.qr(interpolation(n), mode="reduced")[0]


def least_squares(error, prediction):
    """Allow a different unattainable best correction for every sample and channel."""
    n = len(error)
    q = space(n)
    left = error-q@(q.T@error)
    # For fixed W, the C update spans 1, estimated endpoint, local box
    # mean per channel. The global mean is temporal DC, not a 4th mode.
    ix = np.arange(n)
    p = np.vstack((np.zeros_like(prediction[:1]), np.cumsum(prediction, axis=0)))
    a, b = (ix-7).clip(0), (ix+8).clip(max=n)
    nearby = (p[b]-p[a])/(b-a)[:, None]
    basis = np.stack((np.ones_like(prediction), prediction, nearby), 2).transpose(1, 0, 2)
    e = error.T[..., None]
    residual = e-basis@(np.linalg.pinv(basis, rcond=1.e-9)@e)
    return float((left*left).sum()), float((residual*residual).sum())


def add(table, k, **values):
    for key, v in values.items():
        table[k][key] += float(v)


def aggregate(table):
    out = {}
    for k, v in table.items():
        def ratio(a, b):
            return round(v[a]/v[b], 6)
        out[k] = dict(n=int(v["n"]), frames=int(v["frames"]),
            mse={s: ratio(s, "count") for s in ("r8", "r9", "w", "c")},
            degrees={s: ratio(s+"_angle", "joints") for s in ("r8", "r9", "w", "c")},
            w_unreachable=ratio("w_floor", "r8"), c_unreachable=ratio("c_floor", "w"),
            context_hits=int(v["c_improved"]))
    return out


def fixed_state(data, net, ids, t, z):
    n = torch.tensor([min(data.info[i]["frames"], 180) for i in ids], device="cuda")
    begin = torch.tensor([max(0, min((sum(data.info[i]["core"])-180)//2,
                                      data.info[i]["frames"]-180)) for i in ids], device="cuda")
    tick = torch.arange(180, device="cuda")[None]
    ids = torch.tensor(ids, device="cuda")
    ok = tick < n[:, None]
    active = data.mask[ids].repeat_interleave(6, -1) & data.live[None, :]
    target = torch.where(active[:, None] & ok[..., None], data.data[ids[:, None], begin[:, None]+tick], 0.)
    prompt = data.lookup[ids, 0]
    def context(flow):
        return data.evidence(flow, data.text[prompt], data.lexical[prompt], data.coverage[prompt])
    ctx, parts, trust = context(net)
    bias = (z*ok[..., None]).sum(1)/n[:, None]
    amp = .65*((180-n)/90.).clamp(0., 1.)
    noise = z-(bias*amp[:, None]*(parts*trust).repeat_interleave(6, -1))[:, None]
    x = torch.lerp(noise, target, t)
    return x, target, n, ok, active, ctx, parts, context


@torch.no_grad()
def profile(seed):
    primary, a = r10(seed, "cuda")
    old, b = r9(seed, "cuda")
    win = primary.prior
    prior = win.parent
    layers = [prior, win, primary]
    params = [sum(p.numel() for p in m.parameters()) for m in layers]
    params = dict(r8=params[0], window=params[1]-params[0], context=params[2]-params[1])
    data = Observations(primary, seed)
    corrected(data)
    ids = [i for i in data.retained if not data.info[i]["reflected"]]
    check(len({data.info[i]["group"] for i in ids}) == len(ids), "duplicate target")
    mu, sd = [torch.tensor(np.load(Path("stats")/f, allow_pickle=False).reshape(-1)[75:135],
                           device="cuda", dtype=torch.float32) for f in ("Mean.npy","Std.npy")]
    result = {}
    for t in LEVELS:
        table = defaultdict(lambda: defaultdict(float))
        gen = torch.Generator(device="cuda").manual_seed(911073)
        for at in range(0, len(ids), 32):
            group = ids[at:at+32]
            z = torch.randn(len(group), 180, 60, device="cuda", generator=gen)
            x, target, n, valid, mask, lang, parts, context = fixed_state(data, primary, group, t, z)
            clock = torch.full((len(group),), t, device="cuda")
            pred = {}
            for label, net in (("r8", prior), ("r9", old), ("w", win), ("c", primary)):
                ctx, observed = context(old)[:2] if label == "r9" else (lang, parts)
                delta = net(x, clock, ctx, observed, valid)
                pred[label] = x+(1.-t)*delta
            values = torch.stack([target, *pred.values()], 1)
            check(torch.isfinite(values).all(), "invalid endpoints")
            rotations = matrices((values*sd+mu).unflatten(-1, (10, 6))).cpu().numpy()
            values = values.cpu().numpy().astype(float)
            for i, length in enumerate(n.tolist()):
                access = mask[i].cpu().numpy()
                row = data.info[group[i]]
                key = (row["key"] or "context").split("_")[0]
                obs = access.reshape(10, 6).all(-1)
                check(obs.any(), "missing arm")
                all_y = values[i, :, :length][:, :, access]
                actual, r8, r9y, w, c = all_y
                errors = {label: float(np.square(v-actual).sum()) for label, v in zip(pred, all_y[1:], strict=True)}
                q = rotations[i, :, :length][:, :, obs]
                angles = {k+"_angle": float(geodesic(v, q[0]).sum()) for k, v in zip(pred, q[1:], strict=True)}
                first = least_squares(actual-r8, r8)[0]
                last = least_squares(actual-w, w)[1]
                check(first <= errors["w"]+1.e-3 and last <= errors["c"]+1.e-3,
                      "observed head beats proposed lower bound")
                for bucket in ("all", key):
                    add(table, bucket, n=1, frames=length, count=actual.size, joints=length*int(obs.sum()),
                        w_floor=first, c_floor=last, c_improved=errors["c"] < errors["w"], **angles, **errors)
        result[str(t)] = aggregate(table)
        print("ORACLE", seed, t, result[str(t)]["all"], flush=True)
    return dict(models=[a["sha256"], b["sha256"]], parameters=params, sources=len(ids),
                stats=data.summary, levels=result, logic=code("capacity"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    device()
    f = root()/f"capacity_{args.seed}.json"
    check(not f.exists(), "existing probe")
    write(f, profile(args.seed))


if __name__ == "__main__":
    main()
