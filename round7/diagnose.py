"""Matched interventions on frozen R5, for attribution only. No training writes."""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import PACK, bins, load_json, write
from round4.baselines import PROTOCOL, datasets, init
from round5.diagnose import inspect
from round5.sample import Single

ARMS = ("clock", "off", "no_xyz", "no_trunk", "no_legs", "no_anchor",
        "no_ctx", "base_with_history", "base_free", "student_free")
OUT = Path(os.environ["T"])


@contextmanager
def intervene(ad, arm):
    original = ad.velocity

    def change(raw, x, t, cache, *args, **kw):
        ref, mix, *other = cache
        if arm in ("no_trunk", "no_legs", "no_anchor"):
            # Preserve the initial seam weights on ALL joints, then release
            # selected groups. No change to model, CFG or denoising order.
            active = torch.arange(x.shape[1], device=x.device)[None, :, None] >= 12
            drop = {"no_trunk": ad.part == 1, "no_legs": ad.part == 0,
                    "no_anchor": ad.part <= 1}[arm]
            mix = torch.where(active & drop, 0., mix)
        if arm in ("no_anchor", "no_xyz"):
            kw["reconcile"] = False
        return original(raw, x, t, (ref, mix, *other), *args, **kw)

    ad.velocity = change
    hook = None
    if arm == "no_ctx":
        hook = ad.prefix_support_encoder.register_forward_hook(lambda m, a, v: torch.zeros_like(v))
    try:
        yield
    finally:
        if hook is not None:
            hook.remove()
        del ad.velocity


@torch.no_grad()
def main():
    from round3.sample import Runner
    init()
    sets, past = datasets()
    rr = [r for r in sets["primary"] if r["condition"] == "express"]
    ad = Single(rr, "r5_4k")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    hist = load_json(Path(os.environ["Z"])/"r5_4k_isolate.json")["outcomes"]["primary"]["raw"]
    check(len(rr) == len(hist) == 200, "protocol")
    folder = OUT/"attribution"
    folder.mkdir(exist_ok=False)
    try:
        for arm in ARMS:
            scores, files = {}, {}
            for i, (h, n, batch) in enumerate(bins(rr, 10)):
                with intervene(ad.ad, arm):
                    if arm == "student_free":
                        x = Runner.draw(ad, batch, past, 0, n, True)
                    else:
                        if arm == "base_free":
                            h = 0
                        mode = {"clock": "none", "base_with_history": "native"}.get(arm, "no_phase")
                        x = ad.draw(batch, past, h, n, ablation=mode)
                values = x.cpu().numpy()
                check(np.isfinite(values).all(), "non-finite")
                dest = folder/f"{arm}_{i:02d}.npz"
                ids = [r["case_id"] for r in batch]
                np.savez(dest, ids=ids, motion=values[:, -n:])
                files[dest.name] = sha256(dest)
                for r, motion in zip(batch, values):
                    scores[r["case_id"]] = inspect(motion, len(motion)-n, rest, r["action"])
            hit = sum(int(v["raw"]) for v in scores.values())
            side = sum(int(v.get("exact", 0)) for v in scores.values())
            groups = Counter(r["action"] for r in rr if scores[r["case_id"]]["raw"])
            print("ARM", arm, hit, side, groups, flush=True)
            write(folder/(arm+".json"), dict(protocol=PROTOCOL, r5=ad.delta, n=len(scores),
                  hit=hit, side=side, groups=dict(groups), cases=scores, files=files))
    finally:
        ad.ad.remove()


if __name__ == "__main__":
    main()
