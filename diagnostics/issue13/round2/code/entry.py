"""Offline worker. All controls are diagnostic, external to the frozen source."""

import os, sys, json
from pathlib import Path

D = Path(os.environ["D"])
M = Path(os.environ["M"])
assert sys.argv.pop(1) == "worker" and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
sys.path.insert(0, str(M))
for i in [1, *range(3, 14)]:
    pkg = __import__("round" + str(i))
    assert Path(pkg.__file__).resolve().parent == M / pkg.__name__
sys.path.pop(0)
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.cwd()))
import torch, numpy as np
from round13.worker import Graph, Worker, main
from round11.binding import install
from round8.center_graph import CenterGraph
from round8.field import Evidence
from round7.natural import embedding
from round8.data import parent, TEXT
from round3.protocol import load_json
from round3.intent import EXPRESS
from round13.field import Controller
from round13.route import STAND, FLOOR

captions = load_json(parent() / "teacher/manifest.json")["captions"] + TEXT
right = [2, 5, 7, 9]
left = [1, 4, 6, 8]
from policy import (
    bilateral_conflicts,
    unilateral,
    explicit_axis,
    axis_conflicts,
    simple_heads,
    timed_modifier,
    Index,
    split_phase,
    revise,
    window,
)
from transport import transport_decoded
from types import MethodType
from functools import lru_cache

RUN_MODE = os.environ.get("WAVE_TEST_MODE", "")
assert RUN_MODE in ("", "C", "R", "T", "RT") and os.environ.get("R8_FUSE", "0") != "1"
TIMED = RUN_MODE in ("C", "R", "T", "RT")
SAFE = os.environ.get("ISSUE13_TRANSPORT", "1")
if SAFE not in ("0", "1"):
    raise ValueError("invalid ISSUE13_TRANSPORT")


class PhaseGraph(Graph):
    """Bind a request-scoped release buffer to the same packed CUDA graph."""

    def bake(self, case):
        self.variant = self.target
        baseline, self.delta = install(self.ad, int(self.variant.split("_")[1]))
        self.ad = Controller(baseline, self.capture_endpoint)
        field = baseline.field
        ramp = self.ramp = torch.zeros((1, 180, 1), device=self.mu.device, dtype=self.mu.dtype)
        velocity = field.velocity

        def staged(raw, x, t, aux, mu, std, keep, rest):
            # The source is the current solver velocity, not a cached pose.
            self.native_velocity = raw[:, :180, 75:135]
            return velocity(raw, x, t, aux, mu, std, keep, rest)

        def blend(mod, args, out):
            return torch.lerp(out, self.native_velocity, ramp)

        field.velocity = staged
        field.flow.register_forward_hook(blend)
        try:
            CenterGraph.bake(self, case)
        finally:
            for rope, full, _ in self.tables or ():
                rope.freqs_cis = full


def normalized(ev, flow, z, coverage):
    # Same retrieval as round8.field.Evidence until the local language branch.
    sim = z @ flow.keys.T
    native = (sim * 68.0 + ev.prior).softmax(-1)
    mass = (native * ev.observed).sum(-1, keepdim=True)
    rep = (coverage * 23.0 + sim * 51.0 + ev.prior).masked_fill(~ev.observed, -1.0e4).softmax(-1)
    odds = 1.0 + 12.0 * mass * (coverage * rep).sum(-1, keepdim=True)
    w = rep * (mass * odds) + native * (~ev.observed)
    return sim, w / w.sum(-1, keepdim=True)


def calibration(ev, flow, sentence, lexical, coverage):
    z = embedding(sentence, lexical)
    sim, w = normalized(ev, flow, z, coverage)
    trust = ((sim * w).sum(-1, keepdim=True) - 0.65).mul(36.0).sigmoid()
    parts = (w @ ev.available + 0.02 * (w @ flow.parts)) / 1.02
    new = w
    update = None
    if ev.mask is not None:
        new, update = revise(w, sim, ev.mask)
        use = ev.mask & ev.simple
        a = new * use
        focused = a / a.sum(-1, keepdim=True).clamp_min(1.0e-8)
        new = torch.where(update & (a.sum(-1, keepdim=True) >= 0.05), focused, new)
        parts = (new @ ev.available + 0.02 * (new @ flow.parts)) / 1.02
        trust = torch.where(update, torch.maximum(trust, new.max(-1, keepdim=True).values), trust)
        if ev.cued:
            evidence = (w * ev.mask).sum(-1, keepdim=True)
            trust = torch.maximum(trust, torch.where(evidence >= 0.75, evidence, 0.0))
    if ev.ax:
        trust = trust * (
            1.0
            - (w * (ev.transverse | ev.bilateral if ev.single else ev.transverse)).sum(-1, keepdim=True)
        ).clamp_min(0.0)
    ctx = flow.language(10.0 * (0.12 * z + 0.88 * (new @ flow.keys)))
    if not TIMED:

        def short(a):
            return [[int(j), float(a[0, j])] for j in a.topk(3).indices[0].tolist()]

        ev.record.update(
            changed=int(update.item()) if update is not None else 0,
            old_top=short(w),
            top=short(new),
            confidence=float(trust.item()),
            similar=short(sim),
            mass=float((w * ev.mask).sum()) if ev.mask is not None else 0.0,
            part_l=float(parts[0, left].mean()),
            part_r=float(parts[0, right].mean()),
        )
        ref = ev.reference(flow, sentence, lexical, coverage)
        ev.record.update(axis=int(ev.ax), pre_trust=float(ref[2].item()))
        if not ev.record["changed"]:
            torch.testing.assert_close(ctx, ref[0], atol=1.0e-6, rtol=1.0e-6)
    return ctx, parts, trust


class Experiment(Worker):
    compiler = PhaseGraph

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        eng = self.engine
        assert type(eng.ad) == Controller and type(eng.ad.evidence) == Evidence and eng.ad.horizon == 18
        ramp = eng.ramp
        self.retime = False
        if SAFE == "1":
            smoother = eng.pipe.smooth_with_slerp

            def smooth(six, sigma=1.0):
                y = smoother(six, sigma=sigma)
                if not self.retime:
                    return y
                return transport_decoded(y, self.active["n"])

            eng.pipe.smooth_with_slerp = smooth
        ev = eng.ad.evidence
        idx = Index(captions, ev.observed.cpu().numpy())
        device = ev.observed.device

        @lru_cache(256)
        def select(s):
            m = idx.match(s)
            return None if m is None else torch.as_tensor(m, device=device)[None]

        @lru_cache(32)
        def curve(n):
            return torch.as_tensor(window(n), device=ramp.device, dtype=ramp.dtype)

        ev.simple = torch.tensor(simple_heads(captions), device=device)[None]
        ev.bilateral = torch.tensor(bilateral_conflicts(captions), device=device)[None]
        ev.transverse = torch.tensor(axis_conflicts(captions), device=device)[None]
        ev.reference = ev.forward
        ev.forward = MethodType(calibration, ev)
        old = eng.ad.conditions

        def conditions(clean, valid, plans, sentence, strength=1.0):
            assert strength == 1.0 and len(plans) == 1
            info = plans[0]
            supports = info.kind == EXPRESS and info.state in (STAND, FLOOR) and info.direction == 0
            ev.record = self.record
            active = self.active
            enabled = supports and "R" in active["arm"]
            ev.cued = timed_modifier(info.text)
            ev.ax = enabled and bool(explicit_axis(info.text))
            ev.single = unilateral(info.text)
            ev.mask = select(info.text) if enabled and not ev.ax else None
            end = supports and "T" in active["arm"] and split_phase(info.text)[1]
            self.retime = bool(end)
            if end:
                ramp.copy_(curve(active["n"]))
            else:
                ramp.zero_()
            aux, ctx = old(clean, valid, plans, sentence, strength=strength)
            if not TIMED:
                ev.record.update(
                    state=int(info.state),
                    intent=int(info.kind),
                    effective=info.text,
                    release=int(end),
                    direction=int(info.direction),
                )
            return aux, ctx

        eng.ad.conditions = conditions

    def generate(self, req, *, audit=False):
        assert 1 < req["num_frames"] <= 180
        if TIMED:
            self.record = None
            self.active = dict(arm=RUN_MODE, n=req["num_frames"])
            return super().generate(req, audit=audit)
        ctl = json.loads((D / "control.json").read_text())
        assert ctl["arm"] in ("C", "R", "T", "RT")
        self.active = dict(arm=ctl["arm"], n=req["num_frames"])
        self.record = dict(ctl)
        assert req["seed"] == ctl["seed"] and req["num_frames"] == ctl["n"] and req["text"] == ctl["text"]
        result = super().generate(req, audit=audit)
        self.record.update(meta=result["meta"])
        (D / "last_telemetry.json").write_text(json.dumps(self.record, allow_nan=False))
        return result


main(Experiment)
