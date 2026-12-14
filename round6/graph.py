"""One CFG forward at all 16 levels. The final graph includes the contact velocity."""
import torch

from round1.codec import check, decode201
from round3.sample import dup
from round5.graph import Compiled
from .text import parse, STAND
from .stages import terminal
from .train import weights


class ReleaseGraph(Compiled):
    separate_terminal = True

    def __init__(self, runtime, variant, case):
        seed = int(variant.removeprefix("r6_"))
        self.head, self.record = weights(seed)
        self.stand = runtime.pipeline.encode_text({"text": [STAND]})
        super().__init__(runtime, "r5_4k", case)
        self.variant = variant
        self.delta = self.record["sha256"]

    def prepare_text(self, prefix, text):
        check(prefix.shape == (20, 201), "history length")
        return parse(text, decode201(prefix, self.rig)["joints"])

    def inputs(self, features, prefix, info, n, seed):
        args, ctx = super().inputs(features, prefix, info[:4], n, seed)
        if info.order:
            # The additional segment uses only the global vector of the request.
            # The constant release vector was cached once during warmup.
            body, _ = super().inputs(self.stand, prefix, (info.state, info.kind, STAND, False), n, seed)
            args = body[:6] + args[6:]
        return (*args, torch.tensor([info.order], device="cuda")), ctx

    def step(self, model, args, t):
        super().step(model, args[:-1], t)

    def terminal_step(self, model, args, t):
        x, clean, g, c, text_mask, future = args[:6]
        v = model(x=dup(torch.cat((clean, x), 1)), timesteps=t.expand(2), vtxt_input=g,
                  ctxt_input=c, x_mask_temporal=future, ctxt_mask_temporal=text_mask)
        u, p = v[:, 20:].float().chunk(2)
        raw = u+5.*(p-u)
        update, _ = self.ad.velocity(raw, x, t, args[6:12], self.mu, self.std, self.enabled,
                                     self.rest, guide=args[12:14], reconcile=True)
        new = terminal(self.head, x, update, clean, future[:1], args[6:12], args[12:14],
                       args[-1], self.mu, self.std, self.enabled)
        x.add_(new*(1./16.))
