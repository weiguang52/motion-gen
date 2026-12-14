"""Inference-only controls; no optimization and no promotion votes."""
import argparse
import time

import numpy as np
import torch

from round1.codec import check
from round3.protocol import bins, write, load_json
from .baselines import OUT, PROTOCOL, datasets, init
from .evidence import score
from .sample import Supported, RUNS


@torch.no_grad()
def run(mode, *, focus=False):
    init()
    sets, past = datasets()
    rows = sets["primary"]
    label = "pilot" if mode == "pilot" else "all"
    frozen = load_json(OUT/"evaluation"/label/"scores.json")
    ref = frozen[mode]
    runner = Supported(rows, mode)
    info = dict(protocol=PROTOCOL, adapter=runner.delta, mode=mode, results={})
    destination = OUT/"ablations"/(mode+"-focus" if focus else mode)
    destination.mkdir(parents=True, exist_ok=False)
    for key, conditions in (("ungated", ("no_prefix",)), ("no_teacher", ("express",)),
                            ("no_height", ("rise",)), ("no_delta", ("express", "hold", "rise")),
                            ("prior_only", ("express", "hold", "rise"))):
        if focus and key not in ("ungated", "no_teacher"):
            continue
        if key == "prior_only":
            # Last, destructive only to the current in-memory adapter.
            # Keep the predeclared soft gains, teacher and short boundary; no learned tensor.
            for p in runner.ad.parameters():
                p.zero_()
        selected = [r for r in rows if r["condition"] in conditions]
        out = {}
        started = time.monotonic()
        for h, n, rr in bins(selected, 10):
            if key != "prior_only":
                motions = runner.draw(rr, past, h, n, ablation=key).cpu().numpy()
            else:
                # Zero LoRA and other learned coefficients; bypass the fitted vertical head.
                motions = runner.draw(rr, past, h, n, ablation="no_height").cpu().numpy()
            for x, r in zip(motions, rr):
                obs = past[r["prefix_id"]] if h else past["P01"]
                if h:
                    check(np.array_equal(x[:h], obs["hy"]), "changed history")
                v = score(x, r, obs["rest_joints"])
                out[r["case_id"]] = v
        check(len(out) == len(selected), "ablation cases")
        # Only report the measured rows for each ablation. Unmeasured controls
        # never enter a ratio or a cross-duration comparison.
        table = {}
        for kind in conditions:
            ids = [r["case_id"] for r in selected if r["condition"] == kind]
            fields = {"express": ["action_ok", "floor", "side_ok"], "no_prefix": [],
                      "rise": ["high_tail"], "hold": ["still"]}[kind]
            fields += ["success"] if kind == "no_prefix" else ["continuous_success", "seam_ok", "warning"]
            tc = table[kind] = {}
            for name in fields:
                use = [k for k in ids if name in out[k]]
                tc[name] = [sum(out[k][name] for k in use), sum(ref["primary"][k][name] for k in use), len(use)]
            if kind == "rise":
                passed = [out[k] for k in ids if out[k]["continuous_success"]]
                tc["warn_passed"] = [sum(a["warning"] for a in passed), len(passed)]
        write(destination/(key+".json"), out)
        info["results"][key] = dict(n=len(out), counts=table, elapsed=time.monotonic()-started)
        print("control", key, table, flush=True)
    runner.ad.remove()
    write(destination/"summary.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=RUNS)
    p.add_argument("--focus", action="store_true",
                   help="Only measure single-segment bypass and semantic teacher isolation.")
    opts = p.parse_args()
    run(opts.mode, focus=opts.focus)
