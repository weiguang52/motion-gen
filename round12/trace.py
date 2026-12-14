"""Isolated counterfactual measurements, never installed on the formal path.

The CLI calls this worker on adjacent identical inputs. Each request takes exactly
one path. Toggle a single intent ID independently of all text, action and case IDs.
"""
import json
import numpy as np
import torch

from round1.codec import check
from round3.intent import CHANGE, EXPRESS
from round5.worker import main
from round11.worker import Worker, Graph
from .paths import root


class TraceGraph(Graph):
    force = None

    def prepare_text(self, prefix, text):
        plan = super().prepare_text(prefix, text)
        if self.force is None:
            return plan
        check(plan.state == 1, "diagnostic needs a standing history")
        self.before = plan
        return plan._replace(kind=self.force)


class Intervention(Worker):
    compiler = TraceGraph

    def generate(self, req, *, audit=False):
        check(not audit and self.engine.force is None, "unexpected worker mode")
        i = self.count
        eng = self.engine
        # Reverse order on alternate pairs. The text embedding is the same.
        kind = (EXPRESS, CHANGE)[(i % 2) ^ ((i//2) % 2)]
        try:
            eng.force = kind
            result = super().generate(req)
        finally:
            eng.force = None
        aux = eng.buffers[6:]
        active = lambda s: bool(torch.any(s).item())
        signals = dict(index=i, original=eng.before.kind, forced=kind, state=eng.before.state,
                       unchanged_text=eng.before.text == req["text"], floor_release=active(aux[3]),
                       floor_express=active(aux[4]), floor_quiet=active(aux[5]),
                       stand=active(aux[9]), heading=active(aux[11]), b18=active(aux[-1]))
        folder = root()/"intervention"/eng.variant
        # The same pre-decode denormalization as the R6 diagnostic, for timing-independent analysis.
        raw = (eng.buffers[0][0, :req["num_frames"]]*eng.out_std+eng.mu).cpu().numpy()
        with (folder/f"raw_{i:04d}.npy").open("xb") as f:
            np.save(f, raw, allow_pickle=False)
        with (folder/"trace.jsonl").open("a", encoding="utf8") as fp:
            fp.write(json.dumps(signals, allow_nan=False)+"\n")
        return result


if __name__ == "__main__":
    main(Intervention)
