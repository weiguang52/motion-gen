"""Freeze reviewed local observations. Reconstruct every admitted take from source."""
from collections import Counter
import argparse
from pathlib import Path

import numpy as np

from round1.codec import check, read_npz, rotation_matrix, rot6d_to_matrix, sha256
from round3.compose import VERBS
from round3.protocol import PACK, load_json, write
from round5.clean import digest
from round7.bank import parts
from round8.data import lineage, root as eighth
from round9.data import screen, local
from .sources import root, sources, canonical, ninth
from .curation import arms
from .bouts import spans
from .pool import names, choose


def recipe():
    return {k: sha256(Path(__file__).with_name(k+".py"))
            for k in ("sources", "scan", "curation", "bouts", "pool", "data")}


def validate(x, m):
    check(x.ndim == 2 and x.shape[1] == 60 and 35 <= len(x) <= 300 and np.isfinite(x).all(),
          "invalid local input")
    q = x.reshape(len(x), 10, 6)
    check(not q[:, m == 0].any() and rotation_matrix(rot6d_to_matrix(q[:, m == 1])),
          "redaction or rotation error")


def rebuild():
    d = root()/"eligible"
    raw, audit = [load_json(d/k) for k in ("inputs.json", "audit.json")]
    candidates, counts = sources()
    check(candidates == raw["rows"] and counts == raw["stats"], "source list changed")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    for hit in choose():
        i, key = hit["index"], hit["key"]
        src, record = candidates[i], audit["rows"][i]
        check(sha256(src["path"]) == record["raw"], "source changed")
        c, obs = canonical(src, rest)
        check(all(v == record[k] for k, v in obs.items()), "canonical drift")
        a, b = hit["segment"]
        start, stop = hit["core"]
        check(0 <= a <= start < stop <= b <= len(c["joints"]) == record["frames"],
              "out of bounds")
        x, m = local(c["pose_mats"][a:b], names(key))
        f = d/record["file"]
        check(sha256(f) == record["sha256"], "changed tracks")
        extracted = read_npz(f)
        side = slice(None) if key == "clap" else int(key.endswith("_r"))
        check(not extracted["low"][a:b, side].any() and
              np.array_equal(x, extracted["x"][a:b]*m.repeat(6)), "redaction mismatch")
        info = dict(hit, id=f"d10_{i:05d}", raw=record["raw"], path=src["path"],
                    annotation=src["label"], split="train", support=False, parts=names(key),
                    fps=30, frames=b-a, local_core=[start-a, stop-a], origin="new",
                    canonical=obs, forms=["A person "+v+"." for v in VERBS[key]],
                    scope="noncommercial_research/local_only")
        yield info, x, m
    old = ninth()/"short"
    proven = {r["id"]: r for r in load_json(old/"manifest.json")["rows"]}
    for h, x, m in screen():
        file = old/(h["id"]+".npy")
        check(dict(h, sha256=sha256(file)) == proven[h["id"]] and
              np.array_equal(np.load(file, allow_pickle=False), x), "old take changed")
        a, b = 0, len(x)
        if h["key"].startswith("wave_"):
            w, f, _ = arms(x, m, rest)
            s = int(h["key"].endswith("_r"))
            observed = list(spans(w[:, s], f[:, s], False))
            if not observed:
                continue
            _, a, b, _ = max(observed, key=lambda e: e[0])
        yield dict(h, origin="retained", local_core=[a, b]), x, m


def summary(rows):
    return dict(rows=len(rows), groups=len({r["group"] for r in rows}),
                actors=len({r["actor"] for r in rows}), frames=sum(r["frames"] for r in rows),
                counts=Counter(r["key"] for r in rows))


def freeze(create):
    dest = root()/"donors"
    if create:
        dest.mkdir(exist_ok=False)
    held, used, _ = lineage()
    used.update(r["group"] for r in load_json(eighth()/"delta/manifest.json")["rows"])
    rows = []
    for r, x, m in rebuild():
        validate(x, m)
        g, actor = r["group"], r["actor"]
        check(g not in held | used and actor and actor not in held and actor != "unknown",
              "unidentified or overlapping source")
        used.add(g)
        f = dest/(r["id"]+".npy")
        if create:
            with f.open("xb") as h:
                np.save(h, x, allow_pickle=False)
        check(np.array_equal(np.load(f, allow_pickle=False), x), "changed observation")
        rows.append(dict(r, sha256=sha256(f)))
    fresh = [r for r in rows if r["origin"] == "new"]
    stats = {k: summary([r for r in fresh if r["key"].startswith(k)])
             for k in ("wave", "point", "clap", "")}
    check(stats["wave"]["actors"] >= 20 and stats["wave"]["rows"] >= 30 and
          Counter(r["key"] for r in rows if r["origin"] == "retained") ==
          Counter(clap=4, salute_r=2, wave_l=5, wave_r=5), "missing evidence")
    path = dest/"manifest.json"
    record = dict(code=recipe(), rows=rows, digest=digest(rows), added=stats, total=summary(rows),
                  rest=sha256(PACK/"rest.npy"), held=digest(sorted(held)), overlap=0,
                  inputs=sha256(root()/"eligible/inputs.json"), audit=sha256(root()/"eligible/audit.json"),
                  parent=sha256(ninth()/"short/manifest.json"))
    if create:
        write(path, record)
    check(load_json(path) == record, "source replay failure")
    print("REBUILT", len(rows), sha256(path), stats, flush=True)


def donors():
    folder = root()/"donors"
    lock = load_json(folder/"manifest.json")
    check(lock["code"] == recipe() and lock["digest"] == digest(lock["rows"]) and
          lock["parent"] == sha256(ninth()/"short/manifest.json") and
          lock["rest"] == sha256(PACK/"rest.npy"), "unverified sources")
    for r in lock["rows"]:
        path = folder/(r["id"]+".npy")
        check(sha256(path) == r["sha256"], "donor hash")
        x, m = np.load(path, allow_pickle=False), parts(r["parts"])
        validate(x, m)
        yield r, x, m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    freeze(p.parse_args().freeze)
