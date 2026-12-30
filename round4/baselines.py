"""Recover the two Lite controls with exactly the Round 3 sampler and batch order."""
import os
from pathlib import Path
import time

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import ROOT, plan, bins, load_json, write
from round3.sample import Runner, validate_frozen

PROTOCOL = "17b480f049fcb1df36f024122a8025467e9412648840acaa27a7e148281bb799"
OUT = Path(os.environ["W"])


def datasets():
    rows, past = plan()
    check(validate_frozen(rows) == PROTOCOL, "frozen protocol changed")
    swapped = [dict(r, future_frames=270-r["future_frames"]) for r in rows if r["prefix_id"]]
    extras = [dict(r, prompt="A person stays seated on the floor and "+r["prompt"][9:])
              for r in rows if r["condition"] == "express"]
    check(len(swapped) == 600 and len(extras) == 200, "wrong cases")
    return dict(primary=rows, swap=swapped, explicit=extras), past


def init():
    check(torch.cuda.device_count() == 1, "select a single offline GPU")
    torch.manual_seed(20261212)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def record(dest, tag, rows, past, models, meta):
    directory = dest/tag
    directory.mkdir(exist_ok=False, parents=True)
    ids, timing = {}, []
    start = time.monotonic()
    write(directory/"config.json", meta)
    for i, (h, n, rr) in enumerate(bins(rows, 10)):
        a = time.monotonic()
        archive = dict(ids=np.array([r["case_id"] for r in rr]))
        for name, draw in models.items():
            x = draw(rr, past, h, n).cpu().numpy()
            check(x.shape == (len(rr), h+n, 201) and np.isfinite(x).all(), "invalid output")
            if h:
                expected = np.stack([past[r["prefix_id"]]["hy"] for r in rr])
                check(np.array_equal(x[:, :h], expected), "history changed")
            archive[name] = x
        timing.append(time.monotonic()-a)
        path = directory/f"pack_{i:03}.npz"
        with path.open("xb") as f:
            np.savez(f, **archive)
        ids[path.name] = sha256(path)
        if i % 10 == 0:
            print(tag, i, n, round(time.monotonic()-start, 1), flush=True)
    write(directory/"complete.json", dict(**meta, files=ids, per_model=len(rows),
          samples_s=timing, elapsed_s=time.monotonic()-start))
    print(tag, "DONE", len(rows), flush=True)


@torch.no_grad()
def run():
    init()
    sets, past = datasets()
    parent = load_json(ROOT/"predictions/hy/complete.json")
    check(parent["manifest"] == PROTOCOL and parent["batch"] == 10 and parent["per_model"] == 760,
          "archived main comparison changed")
    for tag in ("swap", "explicit"):
        init()
        runner = Runner("hy", sets["primary"] + (sets[tag] if tag == "explicit" else []))
        check(runner.delta == parent["adapter"] and runner.b.checkpoint == parent["checkpoint"],
              "wrong reference weights")
        meta = dict(manifest=PROTOCOL, batch=10, adapter=runner.delta, checkpoint=runner.b.checkpoint,
                    precision="fp32", mode=runner.opt)
        if tag == "swap":
            for idx, (h, n, rr) in enumerate(bins(sets["primary"], 10)):
                if idx not in (0, 59, 60, 75):
                    continue
                f = ROOT/"predictions/hy"/f"pack_{idx:03}.npz"
                check(sha256(f) == parent["files"][f.name], "archive hash")
                with np.load(f, allow_pickle=False) as z:
                    for key, enabled in (("base", False), ("adapt", True)):
                        current = runner.draw(rr, past, h, n, enabled).cpu().numpy()
                        err = float(np.abs(z[key]-current).max())
                        print("primary", idx, key, "max", err, flush=True)
                        check(err == 0., "reference replay mismatch")
        record(OUT/"refs", tag, sets[tag], past,
               {"base": lambda *args: runner.draw(*args, False),
                "adapt": lambda *args: runner.draw(*args, True)}, meta)
        runner.ad.remove()
        del runner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
