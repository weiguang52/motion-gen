"""Optional, unconditioned standing pool using the unchanged R13 bypass."""
from pathlib import Path
import os

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import write
from round4.baselines import init
from round8.center import Single
from round11.binding import install
from round11.paths import device
from round13.field import Controller

TEXTS = (
    "A person stands still with both arms relaxed at their sides.",
    "A person stands upright with their feet planted and their arms hanging down.",
    "A person stands still.",
    "A person is standing straight with their arms by their sides.",
)


@torch.no_grad()
def main():
    device()
    init()
    target = Path(os.environ["K14"])/"neutral.npz"
    check(not target.exists(), "new pool required")
    rows = [dict(prompt=TEXTS[i%4], seed=141000+i, prefix_id="", future_frames=90,
                 case_id=f"G{i:03d}") for i in range(80)]
    model = Single(rows, 20261213, "episode")
    try:
        base, key = install(model.ad, 20261213)
        model.ad = Controller(base)
        tails = {}
        for start in range(0, len(rows), 10):
            part = rows[start:start+10]
            y = model.draw(part, {}, 0, 90).cpu().numpy()
            check(y.shape == (10, 90, 201) and np.isfinite(y).all(), "invalid raw sequence")
            tails.update({r["case_id"]: seq[-20:].copy() for r, seq in zip(part, y)})
        with target.open("xb") as f:
            np.savez(f, **tails)
        write(target.with_suffix(".json"), dict(model=key, weights=model.b.checkpoint,
              data=sha256(target), prompts=rows, batch=10))
        print("NEUTRAL", len(tails))
    finally:
        model.ad.remove()


if __name__ == "__main__":
    main()
