"""Generate the missing complete R4 pilot control with its second flow disabled."""
import os
from pathlib import Path

import torch

from round1.codec import check, sha256
from round4.baselines import datasets, init, PROTOCOL, record
from round4.sample import Supported

PILOT = "e76a393c60374d9450011bd51edc7561aad5a2078f3432d8a46a56b5be8ef025"


@torch.no_grad()
def run():
    sets, past = datasets()
    for tags in (("primary", "swap"), ("explicit",)):
        init()
        runner = Supported(sets["primary"]+(sets["explicit"] if len(tags) == 1 else []), "pilot")
        check(runner.delta == PILOT, "unexpected Round 4 adapter")
        meta = dict(manifest=PROTOCOL, batch=10, adapter=runner.delta, checkpoint=runner.b.checkpoint,
                    source=sha256(Path(__file__)), precision="fp32", mode=runner.opt,
                    variant="r4_single", ablation="no_teacher")

        def draw(rows, history, h, n):
            calls = []
            handle = runner.b.model.register_forward_pre_hook(lambda *args: calls.append(1))
            try:
                v = runner.draw(rows, history, h, n, ablation="no_teacher")
                check(len(calls) == 16, "expected a single CFG batch per step")
                return v
            finally:
                handle.remove()

        for tag in tags:
            record(Path(os.environ["Z"])/"predictions"/"r4_single", tag, sets[tag], past,
                   {"result": draw}, meta)
        runner.ad.remove()
        del runner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
