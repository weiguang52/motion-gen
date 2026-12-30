"""CUDA-synchronized single-request timing. Private offline host only, no HTTP."""
import argparse
import time

import numpy as np
import torch

from round1.backends import _freeze
from round1.codec import check, decode201
from round3.protocol import write
from round3.sample import dup
from .baselines import datasets, init, OUT, PROTOCOL
from .sample import Supported, RUNS


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(mode):
    import yaml
    from hymotion.utils.loaders import load_object
    init()
    sets, past = datasets()
    runner = Supported(sets["primary"], mode)
    opts = yaml.safe_load((runner.b.root/"config.yml").read_text())["train_pipeline_args"]
    encoder = load_object(opts["text_encoder_module"], opts["text_encoder_cfg"])
    _freeze(encoder)

    def encode(text):
        g, c, length = encoder.encode(text=[text])
        m = torch.arange(c.shape[1], device=c.device)[None] < length.to(c.device)[:, None]
        if c.shape[1] < 128:
            missing = 128-c.shape[1]
            c = torch.nn.functional.pad(c, (0, 0, 0, missing))
            m = torch.nn.functional.pad(m, (0, missing))
        g, c = g.float(), c.float()
        u, v = (a.expand_as(b) for a, b in zip(runner.null, (g, c)))
        return torch.cat((u, g)), torch.cat((v, c)), dup(m)

    cases = [r for r in sets["primary"] if r["condition"] == "express" and r["seed"] == 37]
    order = np.random.default_rng(20261212).permutation(len(cases))
    cases = [cases[i] for i in order]
    logs = []
    for i, row in enumerate(cases[:4]+cases):
        n = row["future_frames"]
        rig = past[row["prefix_id"]]["rest_joints"]
        for variant in (("native", "none") if i % 2 == 0 else ("none", "native")):
            t0 = clock()
            emb = encode(row["prompt"])
            t1 = clock()
            pred = runner.draw([row], past, 20, n, ablation=variant, emb=emb)
            t2 = clock()
            decode201(pred[0].cpu().numpy(), rig)
            t3 = clock()
            if i >= 4:
                logs.append(dict(case=row["case_id"], name=variant, n=n, total=1.e3*(t3-t0),
                                 text=1.e3*(t1-t0), denoise=1.e3*(t2-t1), decode=1.e3*(t3-t2)))
        if i % 10 == 0:
            print("latency", i, flush=True)
    runner.ad.remove()
    table = {}
    for variant in ("native", "none"):
        for n in (90, 180):
            data = [r for r in logs if r["name"] == variant and r["n"] == n]
            check(len(data) == 20, "wrong timing denominator")
            name = ("base" if variant == "native" else mode)+"_"+str(n)
            table[name] = {k: np.percentile([row[k] for row in data], [50, 95]).tolist()
                           for k in ("total", "text", "denoise", "decode")}
    write(OUT/(mode+"_latency.json"), dict(protocol=PROTOCOL, mode=mode, adapter=runner.delta,
          device=torch.cuda.get_device_name(), summary=table, logs=logs))
    print("TIMED", {k: v["total"] for k, v in table.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=RUNS)
    run(parser.parse_args().mode)
