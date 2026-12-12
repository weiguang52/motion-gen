"""Extra speed experiment. Capture the exact support / FK kernels *only*.

The denoiser and encoder remain eager. Do not modify the first timing run
or the frozen sampling and scoring entry points. Batch one, prefix only.
"""
import argparse
from contextlib import contextmanager

import numpy as np
import torch

from round1.backends import _freeze
from round1.codec import check, decode201, sha256
from round3.protocol import write, load_json
from round3.sample import dup
from round4.baselines import datasets, init, PROTOCOL
from .clean import project
from .fold import temporarily_fold
from .graph import copy_buffers
from .sample import Single, STEPS
from .speed import clock


class Residual:
    """A disposable inference-only graph bound to one frozen Student."""
    def __init__(self, student):
        self.original = student.velocity
        self.student = student
        self.graph = None
        self.calls = 0
        self.prepare_s = None

    def __call__(self, raw, x, t, cache, mu, std, active, rest, *, guide, reconcile):
        check(not torch.is_grad_enabled() and reconcile and len(guide) == 2 and len(cache) == 6,
              "use a frozen complete prefix")
        args = (raw, x, t, *cache, *guide)
        constants = (mu, std, active, rest)
        if self.graph is None:
            started = clock()
            self.fixed = constants
            self.buffers = tuple(a.clone() for a in args)

            def velocity():
                a = self.buffers
                return self.original(*a[:3], a[3:9], *self.fixed, guide=a[9:], reconcile=True)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    velocity()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.result = velocity()
            self.prepare_s = clock()-started
        check(all(i is j for i, j in zip(constants, self.fixed)), "changed fixed inputs")
        copy_buffers(self.buffers, args)
        self.graph.replay()
        self.calls += 1
        return self.result

    @contextmanager
    def use(self):
        check("velocity" not in vars(self.student), "adapter override")
        before = self.calls
        self.student.velocity = self
        try:
            yield
            check(self.calls == before+16, "not exactly one residual per step")
        finally:
            del self.student.velocity


@torch.no_grad()
def run(mode):
    import yaml
    from hymotion.utils.loaders import load_object
    init()
    sets, past = datasets()
    runner = Single(sets["primary"], mode)
    path = project()/(mode+"_latency.json")
    previous = load_json(path)
    check(previous["protocol"] == PROTOCOL and previous["adapter"] == runner.delta, "wrong timing")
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

    lookup = {r["case_id"]: r for r in sets["primary"]}
    cases = [lookup[r["case"]] for r in previous["logs"] if r["name"] == "merged"]
    check(len(cases) == 40 and len({r["case_id"] for r in cases}) == 40, "changed traffic")
    warm = [next(r for r in sets["primary"] if r["condition"] == kind and r["future_frames"] == n)
            for kind in ("hold", "rise") for n in (90, 180)]
    track = Residual(runner.ad)
    logs, errors = [], []
    try:
        with temporarily_fold(runner.b.model, runner.ad):
            for i, row in enumerate(warm+cases):
                rig = past[row["prefix_id"]]["rest_joints"]
                n = row["future_frames"]
                outputs = {}
                for tag in (("graph", "eager") if i % 2 else ("eager", "graph")):
                    t0 = clock()
                    emb = encode(row["prompt"])
                    t1 = clock()
                    if tag == "graph":
                        with track.use():
                            y = runner.draw([row], past, 20, n, emb=emb)
                    else:
                        y = runner.draw([row], past, 20, n, emb=emb)
                    t2 = clock()
                    a = y[0].cpu().numpy()
                    decode201(a, rig)
                    t3 = clock()
                    outputs[tag] = a
                    if i >= len(warm):
                        logs.append(dict(case=row["case_id"], name=tag, n=n, total=1.e3*(t3-t0),
                                         text=1.e3*(t1-t0), denoise=1.e3*(t2-t1), decode=1.e3*(t3-t2)))
                errors.append(float(np.max(np.abs(outputs["eager"]-outputs["graph"]))))
                check(errors[-1] == 0., "residual graph changed a prediction")
                if i % 10 == 0:
                    print("residual", mode, i, errors[-1], flush=True)
    finally:
        runner.ad.remove()
    table = {}
    for n in (90, 180, 0):
        for tag in ("eager", "graph"):
            data = [r for r in logs if r["name"] == tag and (n == 0 or r["n"] == n)]
            check(len(data) == (20 if n else 40), "timing count")
            table[tag+"_"+str(n)] = {key: np.percentile([r[key] for r in data], [50, 95]).tolist()
                                     for key in ("total", "text", "denoise", "decode")}
    check(len(errors) == 44 and track.calls == len(errors)*16, "incomplete replay")
    write(project()/(mode+"_residual.json"), dict(protocol=PROTOCOL, adapter=runner.delta,
          device=torch.cuda.get_device_name(), order_source=sha256(path), calls=track.calls,
          capture_s=track.prepare_s, equal=len(errors), max_abs=max(errors), summary=table, logs=logs))
    print("RESIDUAL_OK", mode, {k: v["total"] for k, v in table.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=STEPS)
    run(parser.parse_args().variant)
