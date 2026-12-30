"""Audited train-side extraction. Keep only masked upper-body channels during triage."""
import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, read_npz
from round3.protocol import PACK, write, load_json
from round5.clean import digest
from round9.data import local
from .sources import root, sources, canonical, converters

ARMS = ["left_arm", "right_arm"]


def process(item):
    i, row = item
    check(row["db"] in ("am", "bo"), "missing source")
    rest = np.load(PACK / "rest.npy", allow_pickle=False)
    try:
        c, audit = canonical(row, rest)
    except (ValueError, AssertionError, RuntimeError, IndexError) as e:
        return dict(index=i, reason=str(e)[:180])
    x, _ = local(c["pose_mats"], ARMS)
    if len(x) < 51:
        return dict(index=i, reason="too short")
    low = (c["joints"][:, 20:22, 1] < .24)
    file = root() / "eligible" / ("%05d.npz" % i)
    with file.open("xb") as f:
        np.savez(f, x=x.astype(np.float32), low=low)
    return dict(index=i, raw=sha256(row["path"]), file=file.name,
                sha256=sha256(file), frames=len(x), **audit)


def identity():
    return {v: sha256(Path(__file__).with_name(v + ".py")) for v in ("sources", "scan")}


def run(n):
    check(1 <= n <= 6, "worker count")
    dest = root() / "eligible"
    dest.mkdir()
    rows, stats = sources()
    write(dest / "inputs.json", dict(rows=rows, stats=stats, code=identity()))
    converters()
    picked = []
    with get_context("fork").Pool(n) as pool:
        for i, a in enumerate(pool.imap(process, enumerate(rows), chunksize=2)):
            picked.append(a)
            if i % 80 == 0:
                print("EXTRACT", i, len(rows), sum("file" in v for v in picked), flush=True)
    write(dest / "audit.json", dict(rows=picked, source=sha256(dest / "inputs.json"),
                                   digest=digest(picked)))
    print("CONVERTED", Counter((rows[v["index"]]["db"], v.get("reason", "ok")) for v in picked), flush=True)


def records():
    dest = root() / "eligible"
    src = load_json(dest / "inputs.json")
    info = load_json(dest / "audit.json")
    check(src["code"] == identity() and info["source"] == sha256(dest / "inputs.json")
          and digest(info["rows"]) == info["digest"], "stale audit")
    for i, (meta, v) in enumerate(zip(src["rows"], info["rows"], strict=True)):
        check(v["index"] == i, "order")
        if "reason" in v:
            continue
        f = dest / ("%05d.npz" % i)
        check(v["sha256"] == sha256(f), "corrupt track")
        data = read_npz(f)
        yield meta, v, data["x"], data["low"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    run(p.parse_args().jobs)
