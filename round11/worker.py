"""One private worker. Confirm compact captured output against full 360-slot eager."""
from round1.codec import check
from round5.worker import main
from round7.worker import Natural
from round8.center_graph import CenterGraph
from . import packing
from .binding import install


class Graph(CenterGraph):
    def __init__(self, runtime, variant, case):
        check(variant in ("r11_20261213", "r11_20261214"), "invalid private role")
        self.target = variant
        self.tables = None
        super().__init__(runtime, variant.replace("r11_", "r8_"), case)
        check(self.variant == self.target and self.tables, "incomplete research graph")

    def bake(self, case):
        self.variant = self.target
        self.ad, self.delta = install(self.ad, int(self.target.split("_")[1]))
        try:
            super().bake(case)
        finally:
            # Graph owns the compact tables for its lifetime. Subsequent eager
            # calls during verification see the exact full rotary index space.
            for rope, original, _ in self.tables or ():
                rope.freqs_cis = original

    def offset(self, ctx):
        if self.tables is None:
            check(self.merged, "offset before LoRA fold")
            self.tables = packing.prepare(self.model)
        super().offset(ctx)

    def advance(self, model, args, t, last):
        if model is not self.model:
            model = packing.packed(model)
        super().advance(model, args, t, last)

    def verify_request(self, args, ctx, n, seed):
        super().verify_request(args, ctx, n, seed)
        diff = self.guard[-1]["merged_vs_compiled"]
        check(diff["max_mm"] < 1., "compact/360 drift")


class Worker(Natural):
    compiler = Graph

    def __init__(self, rt, variant, history_origin=False):
        super().__init__(rt, variant, history_origin)
        # The existing four parity checks do not include the 75-frame case.
        # Compare active FK to the original layout at all three lengths before
        # the worker handshake. Never use these diagnostics to choose a draw.
        from round8.pilot import roster
        tasks, past = roster()
        for i, n in enumerate((75, 90, 180)):
            examples = [r for r in tasks if r["future_frames"] == n]
            row = examples[(i+1)*21]
            prefix = past[row["prefix_id"]]["hy"]
            info = self.engine.prepare_text(prefix, row["prompt"])
            features = rt.pipeline.encode_text({"text": [info.text]})
            args, ctx = self.engine.inputs(features, prefix, info, n, row["seed"])
            self.engine.verify_request(args, ctx, n, row["seed"])
        check(len(self.engine.guard) == 7, "incomplete parity check")


if __name__ == "__main__":
    main(Worker)
