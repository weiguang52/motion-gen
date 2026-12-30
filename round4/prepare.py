"""Build authenticated derived windows from the private train split only."""
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
import os

import numpy as np

from round1.codec import check, sha256, read_npz, decode201
from round1.prepare import load_json
from round3.prepare import save
from round3.metrics import geodesic, expression
from round3.compose import H, safe_frames
from .windows import augment, durations, digest, POOLS, RISE, EXPRESS, complete

PARENT = "f8e3cdc9fce165cc24d7bf7cdcb375f8a32cf56c0f21e9854ab34723189d4c2e"
TAILS = "3d9bed3c73789756816e2299f927150a171f7d4c012859a09af7697ff4323159"


def worker(job):
    row, rest, pack, tails, out, info, grid, parts = job
    sid, pool = row["id"], row["pool"]
    x = read_npz(pack/"features"/(sid+".npz"))["hy"]
    if info and "length" in info:
        f = tails/(sid+".npz")
        check(sha256(f) == info["sha256"], "extended recording digest")
        z = read_npz(f)["hy"]
        check(z.shape == (H+info["length"], 201) and np.isfinite(z).all() and
              np.allclose(z[:len(x)], x, rtol=0, atol=2.e-5), "discontinuous source "+sid)
        x = np.concatenate([x, z[len(x):]])
    entries = []
    for n in grid:
        y, mode = augment(row, x, rest, n, info)
        c = decode201(y, rest)
        q = c["pose_mats"][H-1:].astype(float)
        speed = float(np.max(geodesic(q[1:], q[:-1]))*30)
        ok = True
        if pool in EXPRESS:
            ok = expression(c["joints"][H:], q[1:], row["action"])
            if row["action"].endswith(("_l", "_r")):
                other = row["action"][:-1]+("l" if row["action"][-1] == "r" else "r")
                ok &= not expression(c["joints"][H:], q[1:], other)
            ok &= bool(safe_frames(c, parts).all())
        if pool in RISE:
            ok = complete(y, rest) and speed < 850.
        pair = row["paired"] or sid
        name = sid+"_"+str(n)
        target = out/"windows"/(name+".npy")
        if ok:
            with target.open("xb") as fd:
                np.save(fd, y, allow_pickle=False)
        values = dict(source=sid, id=name, seconds=n/30, future=n, pool=pool, mode=mode,
                      derived=mode != "native", accepted=bool(ok), parent=pair,
                      sha256=sha256(target) if ok else None, history=digest(y[:H]),
                      peak_deg_s=round(speed, 2), length_before=row["frames"]-H)
        entries.append(values)
    return entries


def build():
    from round3.batch import load_pack
    from round3.protocol import PACK, DATA, CB
    root = Path(os.environ["W"])
    tails = root/"tails"
    out = root/"data"
    rows = load_pack(DATA, CB/"frozen_v1", PACK, PARENT)
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    check(sha256(tails/"index.json") == TAILS, "unexpected tails")
    src = {r["id"]: r for r in load_json(tails/"index.json")}
    lookup = {r["id"]: r for r in rows}
    check(set(src) == {r["id"] for r in rows if r["pool"] in RISE}, "source pool")
    grid = durations(k for k, r in src.items() if r["paired"])
    grid.update(durations(k for k, r in src.items() if not r["paired"]))
    jobs = []
    for r in rows:
        if r["pool"] not in POOLS:
            continue
        k = r["id"]
        parts = lookup[r["parents"][1]]["parts"] if r["pool"] in EXPRESS else ()
        jobs.append((r, rest, PACK, tails, out, src.get(k), grid[r["paired"] or k], parts))
    (out/"windows").mkdir(parents=True, exist_ok=False)
    entries = []
    with get_context("fork").Pool(5) as workers:
        for i, group in enumerate(workers.imap(worker, jobs, 2)):
            entries.extend(group)
            if i % 200 == 0:
                print("prepared", i, len(entries), flush=True)
    # Only expose paired branches if all four controls survived at this duration.
    seen = defaultdict(set)
    for r in entries:
        if r["accepted"]:
            seen[(r["parent"], r["future"])].add(r["pool"])
    required = set(EXPRESS) | {"rise_pair", "still_pair"}
    for r in entries:
        if r["pool"] != "rise" and seen[(r["parent"], r["future"])] != required:
            r["accepted"] = False
            r["incomplete_group"] = True
    histories = {}
    identities = {}
    pools = defaultdict(list)
    rejected = []
    for r in entries:
        parent = r["parent"]
        check(histories.setdefault(parent, r["history"]) == r["history"], "changed prefix")
        if r["pool"] in EXPRESS:
            k = (parent, lookup[r["source"]]["action"], r["future"])
            check(identities.setdefault(k, r["sha256"]) == r["sha256"], "unmatched gesture")
        if r["accepted"]:
            pools[r["pool"]].append(r)
        else:
            rejected.append(r)
    counts = {}
    for pool, variants in pools.items():
        spans = set(r["future"] for r in variants)
        counts[pool] = dict(accepted=len(variants), durations=len(spans),
                            full_3s=sum(r["future"] == 90 for r in variants),
                            full_6s=sum(r["future"] == 180 for r in variants),
                            sources=len(set(r["source"] for r in variants)),
                            native=Counter(str(n) for r in variants if r["mode"] == "native"
                                           for n in (r["future"],) if n in (90, 180)))
        print(pool, counts[pool], flush=True)
    print("rejected", Counter(r["pool"] for r in rejected), flush=True)
    check(set(pools) == set(POOLS) and len(histories) == 520, "missing supervision")
    for categories in (EXPRESS, RISE, ('rise_pair',)):
        check({r["future"] for k in categories for r in pools[k]} == set(range(90, 181)),
              "duration gap")
    manifest = out/"round4.json"
    save(manifest, dict(schema="lite-window-1", parent=PARENT, tail_index=TAILS, counts=counts,
          records=entries, source_code={x: sha256(Path(__file__).with_name(x+".py"))
                                        for x in ("windows", "prepare")}))
    print("PREPARED", len(entries), len(rejected), sha256(manifest), flush=True)


if __name__ == "__main__":
    build()
