"""Offline worker. All controls are diagnostic, external to the frozen source."""

import os, sys, json, pathlib
from pathlib import Path

D = Path(os.environ["D"])
M = Path(os.environ["M"])
assert sys.argv.pop(1) == "worker" and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
sys.path.insert(0, str(M))
for i in [1, *range(3, 14)]:
    pkg = __import__("round" + str(i))
    assert Path(pkg.__file__).resolve().parent == M / pkg.__name__
sys.path.pop(0)
sys.path.insert(0, str(Path.cwd()))
import torch, numpy as np
from round13.worker import Worker, main
from round8.field import Evidence
from round7.natural import embedding
from round8.data import parent, TEXT
from round3.protocol import load_json
from round3.sample import rng
from round3.intent import EXPRESS
from round13.field import Controller
from round7.field import Field as R7
from round8.field import Field as R8
from round13.route import STAND, FLOOR
from round8.center import attenuate
from round5.text import word_features
from round7.graph import NaturalGraph

captions = load_json(parent() / "teacher/manifest.json")["captions"] + TEXT
right = [2, 5, 7, 9]
left = [1, 4, 6, 8]


def host(t):
    return t.detach().cpu().reshape(-1).tolist()


def observe(ev, inputs, out):
    flow, sentence, lexical, coverage = inputs
    z = embedding(sentence, lexical)
    sim = z @ flow.keys.T
    native = (sim * 68.0 + ev.prior).softmax(-1)
    mass = (native * ev.observed).sum(-1, keepdim=True)
    rep = (coverage * 23.0 + sim * 51.0 + ev.prior).masked_fill(~ev.observed, -1.0e4).softmax(-1)
    odds = 1.0 + 12.0 * mass * (coverage * rep).sum(-1, keepdim=True)
    w = rep * (mass * odds) + native * (~ev.observed)
    w = w / w.sum(-1, keepdim=True)
    ws = (sim * w).sum(-1, keepdim=True)
    ctx, parts, trust = out
    torch.testing.assert_close(((ws - 0.65) * 36).sigmoid(), trust, atol=1e-6, rtol=0)
    torch.testing.assert_close((w @ ev.available + 0.02 * (w @ flow.parts)) / 1.02, parts)
    torch.testing.assert_close(flow.language(10 * (0.12 * z + 0.88 * (w @ flow.keys))), ctx)
    assert len(captions) == w.numel()

    def top(col):
        return [
            dict(
                id=int(j),
                text=captions[j],
                cos=float(sim[0, j]),
                weight=float(w[0, j]),
                coverage=float(coverage[0, j]),
            )
            for j in col.topk(3).indices[0].tolist()
        ]

    stats.update(
        max_sim=float(sim.max()),
        weighted_sim=float(ws.item()),
        trust=float(trust.item()),
        parts=host(parts),
        parts_R=float(parts[0, right].mean()),
        parts_L=float(parts[0, left].mean()),
        top3=top(w),
        raw3=top(sim),
        mass=mass.item(),
    )
    # Mechanism-only probes: change local language input, keep parts/trust and DiT text identical.
    mode = control["arm"]
    if mode in ("Z", "Drop1", "Cos"):
        if mode == "Z":
            lang = flow.language(10.0 * z)
        else:
            if mode == "Drop1":
                r = w.scatter(-1, w.argmax(-1, keepdim=True), 0.0)
                r = r / r.sum(-1, keepdim=True).clamp_min(1e-12)
            else:
                r = (sim * 68.0).softmax(-1)
            stats["alternate_top"] = [captions[int(r.argmax())], float(r.max())]
            lang = flow.language(10.0 * (0.12 * z + 0.88 * (r @ flow.keys)))
        return lang, parts, trust


# Diagnostic V0 disables *only* the velocity mixture. Capture one boolean input in the
# offline graph and leave confidence, other-side restraint, DC, and alignment untouched.
flag = None
original_velocity = R7.velocity


def measured_velocity(self, raw, x, t, aux, mu, std, keep, rest):
    global flag
    if flag is None:
        flag = torch.zeros((), dtype=torch.bool, device=raw.device)

        def replace_local(mod, args, out):
            return torch.where(flag, self.native_probe, out)

        self.flow.register_forward_hook(replace_local)
    self.native_probe = raw[:, :180, 75:135]
    return original_velocity(self, raw, x, t, aux, mu, std, keep, rest)


R7.velocity = measured_velocity


class Diagnostic(Worker):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        eng = self.engine
        assert type(eng.ad) == Controller and type(eng.ad.evidence) == Evidence
        assert eng.ad.horizon == 18
        ev = eng.ad.evidence
        nv = eng.ad.flow
        words = torch.tensor(np.stack([word_features(s) for s in captions]), device=nv.keys.device)
        torch.testing.assert_close(nv.keys[:, 768:], words * (0.22**0.5), atol=1.0e-5, rtol=1.0e-5)
        ev.register_forward_hook(observe)
        original = eng.ad.conditions

        def conditions(clean, valid, plans, sentence, strength=1.0):
            assert strength == 1.0
            aux, ctx = original(clean, valid, plans, sentence, strength=control["strength"])
            conf = aux[8].unflatten(-1, (10, 6))
            plan = plans[0]
            expected = (
                torch.tensor(stats["parts"], device=conf.device)
                * stats["trust"]
                * control["strength"]
                * float(plan.state in (STAND, FLOOR) and plan.kind == EXPRESS)
            )
            torch.testing.assert_close(
                conf[0], expected[:, None].expand(10, 6), atol=1.0e-6, rtol=1.0e-5
            )
            stats.update(
                state=int(plan.state),
                intent=int(plan.kind),
                effective=plan.text,
                horizon=eng.ad.horizon,
                controller=type(eng.ad).__module__,
                flow=type(nv).__module__,
                evidence=type(ev).__module__,
                conf=host(conf[0, :, 0]),
                w_R=float(0.97 * conf[0, right].mean()),
                w_L=float(0.97 * conf[0, left].mean()),
            )
            return aux, ctx

        eng.ad.conditions = conditions
        original_inputs = eng.inputs

        def inputs(features, prefix, info, n, seed):
            args, ctx = original_inputs(features, prefix, info, n, seed)
            before = torch.randn(n, 201, device="cuda", generator=rng(seed))
            dc = before[:, 75:135].mean(0)
            after = args[0][0, :n, 75:135]
            drop = (0.65 * min(1.0, (180 - n) / 90.0)) * args[14][0]
            torch.testing.assert_close(after, before[:, 75:135] - dc * drop, atol=2.0e-6, rtol=1e-6)
            rms = lambda y, float_idx: float(y.view(10, 6)[float_idx].square().mean().sqrt())
            diff = dc - after.mean(0)
            stats.update(
                dc_R=float(drop.view(10, 6)[right].mean()),
                dc_L=float(drop.view(10, 6)[left].mean()),
                dc_removed_rms_R=rms(diff, right),
                dc_removed_rms_L=rms(diff, left),
                dc_pre_rms_R=rms(dc, right),
                dc_pre_rms_L=rms(dc, left),
            )
            if control["arm"] == "No18":
                args = (*args[:-1], torch.zeros_like(args[-1]))
            if control["arm"] == "NoDC":
                assert n == 90
                args = (torch.cat([before[None], args[0][:, n:]], dim=1), *args[1:])
            return args, ctx

        eng.inputs = inputs

    def generate(self, req, *, audit=False):
        global control, stats
        control = json.loads((D / "control.json").read_text())
        stats = dict(control)
        flag.fill_(control["arm"] == "V0")
        assert (
            req["seed"] == control["seed"]
            and req["num_frames"] == control["n"]
            and req["text"] == control["text"]
        )
        result = super().generate(req, audit=audit)
        stats.update(meta=result["meta"])
        (D / "last_telemetry.json").write_text(json.dumps(stats, ensure_ascii=False))
        return result


main(Diagnostic)
