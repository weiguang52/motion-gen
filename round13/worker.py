"""One 200-slot graph for every support direction. Diagnostic traces stay off the timed path."""
import os
import numpy as np
from round1.codec import check, decode201
from round5.worker import main
from round8.center_graph import CenterGraph
from round11.binding import install
from round11.worker import Graph as Prior, Worker as Parent
from .field import Controller
from .route import parse
from .paths import ROLES, root


class Graph(Prior):
    def __init__(self, runtime, variant, case):
        check(variant in ROLES, "invalid variant")
        self.capture_endpoint = os.environ.get("R13_TRACE", "") == "1"
        super().__init__(runtime, variant.replace("r13_", "r11_"), case)
        self.variant = variant

    def prepare_text(self, prefix, text):
        check(prefix.shape==(20, 201) and np.isfinite(prefix).all(), "invalid history")
        self.last_plan = parse(text, decode201(prefix, self.rig)["joints"])
        return self.last_plan

    def bake(self, case):
        self.variant = self.target
        baseline, self.delta = install(self.ad, int(self.variant.split("_")[1]))
        self.ad = Controller(baseline, self.capture_endpoint)
        try:
            CenterGraph.bake(self, case)
        finally:
            for rope, full, _ in self.tables or ():
                rope.freqs_cis = full


class Worker(Parent):
    planner = staticmethod(parse)
    compiler = Graph

    def generate(self, req, *, audit=False):
        response = super().generate(req, audit=audit)
        eng = self.engine
        plan = eng.last_plan
        response["meta"].update(support_from=plan.state, support_to=plan.target,
            transfer=plan.direction, redundant=plan.redundant)
        if eng.capture_endpoint:
            f = root()/"ablation"/eng.variant/f"input_{self.count-1:04d}.npy"
            with f.open("xb") as handle:
                np.save(handle, eng.ad.field.trace[0].cpu().numpy(), allow_pickle=False)
        return response


if __name__ == "__main__":
    main(Worker)
