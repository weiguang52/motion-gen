"""Cache R5 proposals only on approved TRAIN histories; no generated clip is a target."""
import argparse
from collections import Counter
import hashlib
import time

import numpy as np
import torch

from round1.codec import check, decode201, read_npz, sha256
from round3.protocol import PACK, load_json, write
from round4.baselines import init
from round4.sample import state_and_route
from round5.batch import training_rows, DATA
from round5.clean import digest
from round5.sample import Single
from .config import output, PARENT, code_id

# Train captions and physically explicit paraphrases. No motion from the validation set.
UP = ("A person rises from the floor to stand upright.",
      "A person stands back up from the ground and holds a standing position.",
      "A person gets up from the ground to a standing position.",
      "A person gets to their feet and stands upright.",
      "A person stands back up.",
      "A person rises from the ground and stays on their feet.")


def collect():
    rows = training_rows()
    allowed = {r.get("segment", r["id"]): r for r in rows
               if r["pool"] in ("rise", "rise_pair", "quiet", "implicit")}
    parent = load_json(PACK / "round3.json")
    actors = sorted({r["actor"] for r in allowed.values()})
    # A development group only for inspecting corrections, NOT a generalization claim:
    # the original R5 student already saw the train partition.
    dev = set(actors[::9])
    rig = np.load(PACK / "rest.npy", allow_pickle=False)
    past, items, excluded = {}, [], Counter()
    for row in parent["records"]:
        sid = row["id"]
        if sid not in allowed:
            continue
        s = allowed[sid]
        check(row["split"] == "train" and row["prefix"] == 20 and not row["parts"]
              and row["license_scope"] == "noncommercial_research"
              and s["actor"] == row["actor"], "not a full approved training clip")
        p = PACK / "features" / (sid + ".npz")
        check(sha256(p) == row["sha256"], "parent changed")
        x = read_npz(p)["hy"][:20]
        j = decode201(x, rig)["joints"]
        if state_and_route(s["text"], j)[0] != 2:
            excluded[row["pool"]] += 1
            continue
        past[sid] = dict(hy=x, joints=j)
        part = "dev" if row["actor"] in dev else "fit"
        kind = {"implicit": "express", "quiet": "hold"}.get(s["pool"], "rise")
        items.append(dict(prefix_id=sid, group=row["group"], actor=row["actor"], kind=kind,
                          part=part, prompt=s["text"], prefix=hashlib.sha256(x.tobytes()).hexdigest()))
    check({r["prefix_id"] for r in items} == set(past), "ambiguous history")
    for key in ("group", "actor", "prefix"):
        check(not ({r[key] for r in items if r["part"] == "fit"} &
                   {r[key] for r in items if r["part"] == "dev"}), "fit/dev leak " + key)
    print("SEATED", Counter((r["kind"], r["part"]) for r in items), "excluded", excluded)
    return items, past


def schedule(items, probe):
    if probe:
        rows = sorted((r for r in items if r["part"] == "dev" and r["kind"] == "rise"),
                      key=lambda r: r["group"])[:20]
        check(len(rows) == 20, "need 20 development prefixes")
        return [dict(r, prompt=p, seed=620100 + i, frames=n) for n in (90, 180)
                for p in UP for i, r in enumerate(rows)]
    return [dict(r, seed=623000 + 2*i + int(n == 180), frames=n)
            for n in (90, 180) for i, r in enumerate(items)]


@torch.inference_mode()
def run(probe):
    init()
    root = output() / ("routing" if probe else "rollout")
    root.mkdir(exist_ok=False)
    items, past = collect()
    rows = schedule(items, probe)
    source = code_id("rollout", "config")
    engine = Single(rows, "r5_4k")
    check(engine.delta == PARENT, "expected frozen R5")
    write(root / "rows.json", rows)
    start = time.monotonic()
    written, index, audit = {}, 0, []
    try:
        for n in (90, 180):
            group = [r for r in rows if r["frames"] == n]
            for i in range(0, len(group), 10):
                batch = group[i:i+10]
                x = engine.draw(batch, past, 20, n).cpu().numpy()
                check(np.isfinite(x).all() and np.array_equal(x[:, :20], np.stack([
                    past[r["prefix_id"]]["hy"] for r in batch])), "history or finite error")
                f = root / f"proposal_{index:04d}.npy"
                with f.open("xb") as fh:
                    np.save(fh, x, allow_pickle=False)
                written[f.name] = dict(sha256=sha256(f), start=len(audit), size=len(batch))
                audit.extend(batch)
                index += 1
                if probe or index % 10 == 0:
                    print("batch", index, "total", len(audit), "seconds", round(time.monotonic()-start, 1))
    finally:
        engine.ad.remove()
    check(audit == rows, "batch order changed")
    write(root / "manifest.json", dict(parent=PARENT, data=DATA, files=written, count=len(audit),
          rows=digest(rows), source=source, seconds=time.monotonic()-start, probe=probe))
    print("COMPLETE", len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    run(cli.parse_args().probe)
