"""One-pass phase experiment, limited to pre-rise expressions, in an isolated worker."""
import numpy as np
import torch

from round1.codec import check
from round5.worker import main
from .config import SEEDS, output
from .graph import ReleaseGraph
from .palm import window
from round3.intent import CHANGE, QUIET, EXPRESS
from .worker import Research


def align(guide):
    # The articulation model has a nominal 32-frame cycle. Lead by a
    # quarter-cycle so both turning points occur after lifting. Do not
    # accelerate the gesture, change its ramp, or delay the support release.
    return torch.cat([guide[:, 8:], guide[:, -1:].expand(-1,8,-1)], 1)


class ProbeGraph(ReleaseGraph):
    def __init__(self, runtime, variant, case):
        policy, seed = variant.split("_")
        check(policy == "paired" and int(seed) in SEEDS, "unknown ablation")
        self.lead = False
        super().__init__(runtime, "r6_"+seed, case)
        self.variant = variant

    def inputs(self, features, prefix, info, n, seed):
        args, ctx = super().inputs(features, prefix, info, n, seed)
        if self.lead and info.order < 0:
            args = (*args[:12], align(args[12]), *args[13:])
        return args, ctx


class Inspect(Research):
    compiler = ProbeGraph

    def generate(self, req, *, audit=False):
        # Both clocks use the exact same graph and worker. Consecutive requests
        # are a pair with identical text, seed, frames and observed prefix.
        engine = self.engine
        engine.lead = bool(self.count % 2)
        policy = "quarter" if engine.lead else "normal"
        answer = super().generate(req, audit=audit)
        # Diagnostic copy outside the timed run. Do not add fields to the HTTP response.
        folder = output()/"phase"/(policy+"_"+engine.variant.split("_")[1])
        n = int(req["num_frames"])
        raw = (engine.buffers[0][0,:n]*engine.out_std+engine.mu).cpu().numpy()
        check(raw.shape == (n,201) and np.isfinite(raw).all(), "bad raw motion")
        with (folder/f"raw_{(self.count+1)//2:03}.npy").open("xb") as f:
            np.save(f, raw, allow_pickle=False)
        return answer


class PalmGraph(ReleaseGraph):
    """Optional post-integration projection, inside the same final CUDA graph."""
    def terminal_step(self, model, args, t):
        super().terminal_step(model, args, t)
        x, clean, valid = args[0], args[1], args[5][:1]
        n = valid[:, 20:].sum(1)
        release, express, quiet = [m[:, 0].long() for m in args[9:12]]
        kind = release*CHANGE + express*EXPRESS + quiet*QUIET
        seq = x[:, :180]*self.out_std+self.mu
        prev = clean[:, -1:]*self.out_std+self.mu
        final = window(seq, prev, kind, self.head.plane, n)
        loc = slice(123,135)
        upd = (final[..., loc]-self.mu[loc])/self.std[loc]
        where = ((kind == EXPRESS) | (kind == QUIET))[:,None] & valid[:,20:200]
        value = torch.where(where[...,None] & self.enabled[loc], upd, x[:,:180,loc])
        x[:,:180,loc].copy_(value)


class WithPalm(Research):
    compiler = PalmGraph


if __name__ == "__main__":
    import sys
    main(WithPalm if sys.argv[1].startswith("r6_") else Inspect)
