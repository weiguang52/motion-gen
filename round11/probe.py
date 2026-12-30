"""Controlled interventions on the *development* split, never used by the service."""
import argparse
from pathlib import Path
import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import init
from round5.clean import digest
from round8.center import Single
from round8.pilot import roster
from round9.binding import install as r9
from round10.binding import install as r10
from round10.learn import weights
from .paths import SEEDS, device, root, eighth, code

MODES = ("r8", "r9", "win", "full", "no_edge", "wide", "narrow", "last", "first")


def change(aux, mode, step):
    # Vary just the expressive arm history envelope. Legs, head, evidence,
    # missing-limb regularization, draw, text and terminal stay untouched.
    if mode in ("no_edge", "wide", "narrow", "last", "first"):
        blend = aux[1].clone()
        arm = blend[..., 75:135].unflatten(-1, (10, 6))
        for sl in (slice(1, 3), slice(4, 10)):
            v = arm[:, :, sl]
            if mode in ("wide", "narrow"):
                i = (1.+torch.arange(v.shape[1], device=v.device))/(20 if mode == "wide" else 8)
                u = i.clamp(0., 1.)
                v.copy_((.98*(1.-u*u*(3.-2.*u)))[None, :, None, None])
            elif mode == "no_edge" or (mode == "last" and step < 15) or (mode == "first" and step == 15):
                v.zero_()
        return (aux[0], blend, *aux[2:])
    return aux


def capture(engine, batch, past, n, mode):
    ad = engine.ad
    velocity = ad.velocity
    history = []
    proposals = []

    def collect(net, args, out):
        proposals.append(out[:, :24, 24:36].detach().clone())

    def record(raw, x, t, aux, mu, std, keep, rest):
        updated = change(aux, mode, len(history))
        v = velocity(raw, x, t, updated, mu, std, keep, rest)
        i = (slice(None), slice(0, 24), slice(99, 111))
        j = slice(99, 111)
        s = torch.where(keep[j], std[j], 0.)
        safe = mu[j]
        conf = aux[8][:, None, 24:36]
        nv, lv = raw[i], proposals[-1]
        mixed = torch.lerp(nv, lv, .97*conf)
        def physical(delta):
            return (x[i]+(1.-t[:, None, None])*delta)*s+safe
        history.append(torch.stack([physical(y) for y in (nv, lv, mixed, v[i])], 1))
        return v

    hook = ad.flow.register_forward_hook(collect)
    ad.velocity = record
    try:
        y = engine.draw(batch, past, 20, n)
    finally:
        hook.remove()
        del ad.velocity
    check(len(history) == len(proposals) == 16, "step count")
    z = torch.stack(history, 1)
    check(torch.isfinite(z).all(), "invalid probe")
    return z.cpu().numpy(), y.cpu().numpy()


@torch.no_grad()
def run(seed, modes):
    device()
    init()
    all_rows, past = roster()
    check(digest(all_rows) == load_json(eighth()/"prior_dev"/f"episode_{seed}"/"scores.json")["digest"],
          "wrong development split")
    tasks = [r for r in all_rows if r["action"].startswith(("wave_", "point_"))]
    check(len(tasks) == 96 and len(set(modes)) == len(modes), "unexpected diagnostics")
    out = root()/"probe"/str(seed)
    out.mkdir(exist_ok=False, parents=True)
    engine = Single(tasks, seed, "episode")
    base_flow, base_meta, base_hands = engine.ad.flow, engine.ad.record, engine.ad.fingers
    try:
        for mode in modes:
            if mode == "r8":
                engine.ad.flow, engine.ad.record, engine.ad.fingers = base_flow, base_meta, base_hands
            elif mode == "r9":
                r9(engine.ad, seed)
            else:
                r10(engine.ad, seed)
                if mode == "win":
                    engine.ad.flow, engine.ad.record = weights(seed, "cuda", "w1760")
            engine.ad.eval()
            ids, endpoint, result = [], [], []
            for n in (75, 90, 180):
                rows = [r for r in tasks if r["future_frames"] == n]
                for i in range(0, len(rows), 8):
                    b = rows[i:i+8]
                    z, y = capture(engine, b, past, n, mode)
                    endpoint.append(z)
                    result.append(y[:, 19:44, 99:111])
                    for r, m in zip(b, y, strict=True):
                        check(np.array_equal(m[:20], past[r["prefix_id"]]["hy"]), "history changed")
                        ids.append(r["case_id"])
            p = out/(mode+".npz")
            with p.open("xb") as f:
                np.savez(f, ids=np.array(ids), stage=np.concatenate(endpoint), response=np.concatenate(result))
            write(p.with_suffix(".json"), dict(seed=seed, mode=mode, tasks=digest(tasks),
                  model=engine.ad.record["sha256"], probe=code("probe"), result=sha256(p)))
            print("TRACE", seed, mode, len(ids), flush=True)
    finally:
        engine.ad.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    a = p.parse_args()
    run(a.seed, a.modes)
